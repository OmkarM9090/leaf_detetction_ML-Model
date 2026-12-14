"""Official Drona Aviation Pluto camera FrameSource using plutocam + FFmpeg rawvideo BGR24."""

from __future__ import annotations

import os
import shutil
import subprocess
import threading
import time
from collections import deque
from typing import Iterator, Sequence

import numpy as np
from PIL import Image

from leafguard_sdk.framesource import FrameSource
from leafguard_sdk.schemas import FramePacket


def check_pluto_prerequisites(
    plutocam_bin: str = "plutocam",
    ffmpeg_bin: str = "ffmpeg",
) -> dict[str, str]:
    """Verify that plutocam and ffmpeg executables are discoverable on PATH."""
    pluto_path = shutil.which(plutocam_bin)
    if not pluto_path:
        raise FileNotFoundError(
            f"'{plutocam_bin}' executable not found on PATH. Install with: pip install plutocam"
        )
    ffmpeg_path = shutil.which(ffmpeg_bin)
    if not ffmpeg_path:
        raise FileNotFoundError(
            f"'{ffmpeg_bin}' executable not found on PATH. Install FFmpeg and add its bin/ folder to PATH."
        )
    return {"plutocam": pluto_path, "ffmpeg": ffmpeg_path}


def _read_exact_bytes(stream: object, n_bytes: int) -> tuple[bytes | None, bool]:
    """Read exactly `n_bytes` from stdout; return (bytes, is_truncated)."""
    chunks: list[bytes] = []
    remaining = n_bytes
    read_fn = getattr(stream, "read")
    while remaining > 0:
        chunk = read_fn(remaining)
        if not chunk:
            return None, len(chunks) > 0
        chunks.append(chunk)
        remaining -= len(chunk)
    data = b"".join(chunks)
    if len(data) != n_bytes:
        return None, True
    return data, False


def _drain_stderr(pipe: object, tail: deque[str]) -> None:
    """Drain subprocess stderr continuously into a bounded ring buffer to prevent pipe deadlocks."""
    if pipe is None:
        return
    try:
        for raw_line in iter(pipe.readline, b""):  # type: ignore[attr-defined]
            line = raw_line.decode("utf-8", errors="replace").strip()
            if line:
                tail.append(line)
    except Exception:
        pass


class PlutoCamFrameSource(FrameSource):
    """Hardware-safe FrameSource wrapping Drona Aviation's `plutocam | ffmpeg` BGR24 pipeline.

    Supports configurable resolution (default 2048x1152 per Drona Aviation's PlutoCam examples, or
    720p/480p via explicit FFmpeg scaling), bounded latest-frame buffering, stderr draining,
    stream timeout detection, and bounded reconnects.
    """

    def __init__(
        self,
        width: int = 2048,
        height: int = 1152,
        scale_output: bool = True,
        sample_fps: float = 5.0,
        max_frames: int | None = None,
        frame_timeout_s: float = 6.0,
        max_reconnects: int = 2,
        reconnect_backoff_s: float = 1.5,
        plutocam_cmd: Sequence[str] | None = None,
        ffmpeg_cmd: Sequence[str] | None = None,
    ) -> None:
        if width < 64 or height < 64:
            raise ValueError(f"Invalid frame dimensions {width}x{height}; minimum is 64x64.")
        self.width = int(width)
        self.height = int(height)
        self.scale_output = bool(scale_output)
        self.sample_fps = max(0.2, float(sample_fps))
        self.max_frames = max_frames
        self.frame_timeout_s = max(0.2, float(frame_timeout_s))
        self.max_reconnects = max(0, int(max_reconnects))
        self.reconnect_backoff_s = max(0.1, float(reconnect_backoff_s))
        self.source_name = f"pluto_cam_{self.width}x{self.height}"

        self._plutocam_cmd = list(plutocam_cmd) if plutocam_cmd is not None else None
        self._ffmpeg_cmd = list(ffmpeg_cmd) if ffmpeg_cmd is not None else None

        self._pluto_proc: subprocess.Popen[bytes] | None = None
        self._ffmpeg_proc: subprocess.Popen[bytes] | None = None
        self._latest_bgr: deque[tuple[np.ndarray, float]] = deque(maxlen=1)
        self._frame_event = threading.Event()
        self._reader_thread: threading.Thread | None = None
        self._reader_error: str | None = None
        self._stderr_tail: deque[str] = deque(maxlen=32)
        self._stopped = False
        self.dropped_frames = 0
        self.reconnect_count = 0

    def _build_commands(self) -> tuple[list[str], list[str]]:
        if self._plutocam_cmd is not None and self._ffmpeg_cmd is not None:
            return self._plutocam_cmd, self._ffmpeg_cmd

        bins = check_pluto_prerequisites()
        pluto_cmd = self._plutocam_cmd or [bins["plutocam"], "stream", "start", "--out-file", "-"]
        if self._ffmpeg_cmd is not None:
            ff_cmd = self._ffmpeg_cmd
        else:
            ff_cmd = [bins["ffmpeg"], "-hide_banner", "-loglevel", "warning", "-i", "-"]
            if self.scale_output:
                ff_cmd.extend(["-vf", f"scale={self.width}:{self.height}"])
            ff_cmd.extend(["-f", "rawvideo", "-pix_fmt", "bgr24", "-"])
        return pluto_cmd, ff_cmd

    def _start_pipeline(self) -> None:
        pluto_cmd, ff_cmd = self._build_commands()
        self._reader_error = None
        self._latest_bgr.clear()
        self._frame_event.clear()

        creationflags = subprocess.CREATE_NO_WINDOW if os.name == "nt" and hasattr(subprocess, "CREATE_NO_WINDOW") else 0
        self._pluto_proc = subprocess.Popen(
            pluto_cmd,
            stdout=subprocess.PIPE,
            stderr=subprocess.PIPE,
            shell=False,
            creationflags=creationflags,
        )
        assert self._pluto_proc.stdout is not None
        self._ffmpeg_proc = subprocess.Popen(
            ff_cmd,
            stdin=self._pluto_proc.stdout,
            stdout=subprocess.PIPE,
            stderr=subprocess.PIPE,
            shell=False,
            creationflags=creationflags,
        )
        # Allow plutocam to receive SIGPIPE/EOF cleanly if ffmpeg exits
        self._pluto_proc.stdout.close()

        threading.Thread(target=_drain_stderr, args=(self._pluto_proc.stderr, self._stderr_tail), daemon=True).start()
        threading.Thread(target=_drain_stderr, args=(self._ffmpeg_proc.stderr, self._stderr_tail), daemon=True).start()

        self._reader_thread = threading.Thread(target=self._reader_loop, daemon=True)
        self._reader_thread.start()

    def _reader_loop(self) -> None:
        assert self._ffmpeg_proc is not None and self._ffmpeg_proc.stdout is not None
        expected_bytes = self.width * self.height * 3
        stdout = self._ffmpeg_proc.stdout
        while not self._stopped:
            raw, truncated = _read_exact_bytes(stdout, expected_bytes)
            if raw is None:
                self._reader_error = "incomplete_frame" if truncated else "stream_eof"
                self._frame_event.set()
                break
            arr = np.frombuffer(raw, dtype=np.uint8).reshape((self.height, self.width, 3)).copy()
            if len(self._latest_bgr) == self._latest_bgr.maxlen:
                self.dropped_frames += 1
            self._latest_bgr.append((arr, time.monotonic()))
            self._frame_event.set()

    def _stop_processes(self) -> None:
        for proc in (self._ffmpeg_proc, self._pluto_proc):
            if proc is None:
                continue
            for pipe in (proc.stdin, proc.stdout, proc.stderr):
                try:
                    if pipe is not None:
                        pipe.close()
                except Exception:
                    pass
            try:
                if proc.poll() is None:
                    proc.terminate()
                    proc.wait(timeout=1.5)
            except Exception:
                try:
                    proc.kill()
                except Exception:
                    pass
        self._ffmpeg_proc = None
        self._pluto_proc = None

    def frames(self) -> Iterator[FramePacket]:
        self._stopped = False
        self._start_pipeline()
        min_interval = 1.0 / self.sample_fps
        last_emit = 0.0
        fid = 0
        yielded = 0

        try:
            while not self._stopped:
                if self.max_frames is not None and yielded >= self.max_frames:
                    break

                signaled = self._frame_event.wait(timeout=self.frame_timeout_s)
                if not signaled or (self._reader_error and not self._latest_bgr):
                    reason = self._reader_error or f"timeout_after_{self.frame_timeout_s}s"
                    if self.reconnect_count < self.max_reconnects and not self._stopped:
                        self.reconnect_count += 1
                        self._stop_processes()
                        time.sleep(self.reconnect_backoff_s * self.reconnect_count)
                        self._start_pipeline()
                        continue
                    tail = " | ".join(list(self._stderr_tail)[-3:])
                    raise RuntimeError(f"Pluto camera stream interrupted ({reason}). {tail}".strip())

                self._frame_event.clear()
                if not self._latest_bgr:
                    continue
                bgr, ts = self._latest_bgr.pop()
                if (ts - last_emit) < min_interval and last_emit > 0.0:
                    self.dropped_frames += 1
                    continue

                rgb_arr = bgr[:, :, ::-1].copy()
                pil_rgb = Image.fromarray(rgb_arr, mode="RGB")
                last_emit = ts
                yield FramePacket(
                    frame_id=fid,
                    timestamp_s=round(ts, 4),
                    source_name=self.source_name,
                    rgb_image=pil_rgb,
                    width=self.width,
                    height=self.height,
                )
                fid += 1
                yielded += 1
        finally:
            self.close()

    def close(self) -> None:
        self._stopped = True
        self._frame_event.set()
        self._stop_processes()
