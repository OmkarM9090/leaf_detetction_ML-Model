"""Hardware-independent FrameSource abstractions for images, recorded video, webcams, and future Drona adapters."""

from __future__ import annotations

import ipaddress
import time
from abc import ABC, abstractmethod
from collections import deque
from pathlib import Path
from typing import Iterator
from urllib.parse import urlparse

import numpy as np
from PIL import Image, ImageOps

from leafguard_sdk.schemas import FramePacket


def check_frame_quality(rgb: Image.Image, min_dim: int = 128) -> list[str]:
    """Compute lightweight non-color-biased quality warnings (resolution, exposure, blur)."""
    warnings: list[str] = []
    if min(rgb.size) < min_dim:
        warnings.append(f"Low resolution ({rgb.width}x{rgb.height}); move closer or increase resolution.")
    gray = np.asarray(rgb.convert("L"), dtype=np.float32)
    mean_luma = float(gray.mean())
    if mean_luma < 35.0:
        warnings.append("Image appears underexposed (very dark).")
    elif mean_luma > 235.0:
        warnings.append("Image appears overexposed (very bright).")
    gx = np.abs(np.diff(gray, axis=1)).mean()
    gy = np.abs(np.diff(gray, axis=0)).mean()
    if (gx + gy) < 3.0:
        warnings.append("Image appears blurry or low-detail.")
    return warnings


def validate_network_camera_url(url: str, allowlisted_hosts: set[str] | None = None) -> str:
    """Validate network stream URL against SSRF and require explicit host allowlist."""
    parsed = urlparse(url.strip())
    if parsed.scheme not in {"rtsp", "http", "https"}:
        raise ValueError(f"Unsupported camera URL scheme: {parsed.scheme!r}")
    host = (parsed.hostname or "").lower()
    if not host:
        raise ValueError("Camera URL missing hostname.")
    if not allowlisted_hosts or host not in {h.lower() for h in allowlisted_hosts}:
        raise PermissionError(f"Camera host {host!r} is not in the explicit allowlist.")
    try:
        ip = ipaddress.ip_address(host)
        if ip.is_link_local or ip.is_multicast:
            raise PermissionError(f"Blocked link-local/multicast camera IP: {host}")
    except ValueError:
        pass
    return url.strip()


class FrameSource(ABC):
    """Protocol for image, recorded video, webcam, and future drone camera sources."""

    source_name: str
    dropped_frames: int = 0

    @abstractmethod
    def frames(self) -> Iterator[FramePacket]:
        """Yield RGB FramePacket items until exhausted or stopped."""

    @abstractmethod
    def close(self) -> None:
        """Release underlying capture resources gracefully."""

    def __enter__(self) -> "FrameSource":
        return self

    def __exit__(self, *_args: object) -> None:
        self.close()


class ImageFrameSource(FrameSource):
    """Deterministic FrameSource over one or more local image files."""

    def __init__(self, paths: Path | list[Path]) -> None:
        self.paths = [paths] if isinstance(paths, Path) else list(paths)
        self.source_name = f"images({len(self.paths)})"

    def frames(self) -> Iterator[FramePacket]:
        t0 = time.monotonic()
        for idx, p in enumerate(self.paths):
            with Image.open(p) as im:
                rgb = ImageOps.exif_transpose(im).convert("RGB")
                yield FramePacket(
                    frame_id=idx,
                    timestamp_s=round(time.monotonic() - t0, 4),
                    source_name=p.name,
                    rgb_image=rgb,
                    width=rgb.width,
                    height=rgb.height,
                )

    def close(self) -> None:
        return None


class VideoFileFrameSource(FrameSource):
    """Deterministic recorded MP4/video replay with explicit BGR->RGB conversion and FPS sampling."""

    def __init__(self, video_path: Path, sample_fps: float = 3.0, max_frames: int = 300) -> None:
        self.video_path = Path(video_path)
        if not self.video_path.exists():
            raise FileNotFoundError(f"Video file not found: {self.video_path}")
        self.sample_fps = max(0.2, float(sample_fps))
        self.max_frames = max(1, int(max_frames))
        self.source_name = self.video_path.name
        self._cap = None
        self.total_frames_read = 0

    def frames(self) -> Iterator[FramePacket]:
        import cv2

        cap = cv2.VideoCapture(str(self.video_path))
        if not cap.isOpened():
            raise RuntimeError(f"Failed to open video file: {self.video_path}")
        self._cap = cap

        native_fps = float(cap.get(cv2.CAP_PROP_FPS) or 30.0)
        if native_fps <= 0 or native_fps > 240:
            native_fps = 30.0
        stride = max(1, int(round(native_fps / self.sample_fps)))

        yielded = 0
        raw_idx = 0
        try:
            while yielded < self.max_frames:
                ok, bgr = cap.read()
                if not ok or bgr is None:
                    break
                self.total_frames_read += 1
                if raw_idx % stride == 0:
                    rgb_arr = cv2.cvtColor(bgr, cv2.COLOR_BGR2RGB)
                    pil_rgb = Image.fromarray(rgb_arr)
                    yield FramePacket(
                        frame_id=raw_idx,
                        timestamp_s=round(raw_idx / native_fps, 4),
                        source_name=self.source_name,
                        rgb_image=pil_rgb,
                        width=pil_rgb.width,
                        height=pil_rgb.height,
                        metadata={"native_fps": native_fps, "stride": stride},
                    )
                    yielded += 1
                else:
                    self.dropped_frames += 1
                raw_idx += 1
        finally:
            self.close()

    def close(self) -> None:
        if self._cap is not None:
            self._cap.release()
            self._cap = None


class WebcamFrameSource(FrameSource):
    """Live local webcam or allowlisted stream with bounded latest-frame queue and reconnect backoff."""

    def __init__(
        self,
        device_or_url: int | str = 0,
        sample_fps: float = 3.0,
        max_frames: int = 120,
        queue_size: int = 2,
        max_reconnects: int = 3,
        allowlisted_hosts: set[str] | None = None,
    ) -> None:
        if isinstance(device_or_url, str):
            validate_network_camera_url(device_or_url, allowlisted_hosts=allowlisted_hosts)
        self.target = device_or_url
        self.sample_fps = max(0.2, float(sample_fps))
        self.max_frames = max(1, int(max_frames))
        self.max_reconnects = max(0, int(max_reconnects))
        self.source_name = f"camera:{device_or_url}"
        self._queue: deque[FramePacket] = deque(maxlen=max(1, queue_size))
        self._cap = None
        self._stopped = False

    def frames(self) -> Iterator[FramePacket]:
        import cv2

        reconnects = 0
        yielded = 0
        min_interval = 1.0 / self.sample_fps
        last_emit = 0.0
        fid = 0

        while not self._stopped and yielded < self.max_frames:
            if self._cap is None or not self._cap.isOpened():
                self._cap = cv2.VideoCapture(self.target)
                if not self._cap.isOpened():
                    if reconnects >= self.max_reconnects:
                        raise RuntimeError(f"Camera disconnected and max reconnects ({self.max_reconnects}) exceeded.")
                    backoff = min(4.0, 0.5 * (2**reconnects))
                    reconnects += 1
                    time.sleep(backoff)
                    continue
                reconnects = 0

            ok, bgr = self._cap.read()
            if not ok or bgr is None:
                self._cap.release()
                self._cap = None
                continue

            now = time.monotonic()
            if (now - last_emit) < min_interval:
                self.dropped_frames += 1
                continue

            rgb_arr = cv2.cvtColor(bgr, cv2.COLOR_BGR2RGB)
            pil_rgb = Image.fromarray(rgb_arr)
            pkt = FramePacket(
                frame_id=fid,
                timestamp_s=round(now, 4),
                source_name=self.source_name,
                rgb_image=pil_rgb,
                width=pil_rgb.width,
                height=pil_rgb.height,
            )
            if len(self._queue) == self._queue.maxlen:
                self.dropped_frames += 1
            self._queue.append(pkt)
            last_emit = now
            fid += 1
            yielded += 1
            yield self._queue.pop()

        self.close()

    def close(self) -> None:
        self._stopped = True
        if self._cap is not None:
            self._cap.release()
            self._cap = None


class DronaCameraAdapter(FrameSource):
    """Documented integration boundary for future Drona Aviation camera stream (P2)."""

    def __init__(self, endpoint_config: dict[str, str] | None = None) -> None:
        self.source_name = "drona_camera_adapter_unconfirmed"
        self.endpoint_config = endpoint_config or {}

    def frames(self) -> Iterator[FramePacket]:
        raise NotImplementedError(
            "Drona Aviation live camera adapter is pending confirmed hardware/protocol discovery (P2). "
            "Use VideoFileFrameSource for recorded flight footage."
        )

    def close(self) -> None:
        return None
