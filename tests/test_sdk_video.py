"""Tests for LeafGuardClient SDK, FrameSource video replay, SSRF guard, and Drona adapter."""

from __future__ import annotations

from pathlib import Path

import cv2
import numpy as np
import pytest
from PIL import Image

from leafguard_sdk import (
    DronaCameraAdapter,
    ImageFrameSource,
    LeafGuardClient,
    VideoFileFrameSource,
)
from leafguard_sdk.framesource import validate_network_camera_url


def test_sdk_image_frame_and_batch_with_real_model(tmp_path: Path) -> None:
    client = LeafGuardClient(device="cpu")
    info = client.model_info()
    assert info["num_classes"] == 38
    assert info["localization_supported"] is False

    img_path = tmp_path / "sample.jpg"
    Image.new("RGB", (224, 224), color=(50, 140, 50)).save(img_path)

    out_img = client.predict_image(img_path)
    assert out_img.status in {"LEAF_DETECTED", "NON_LEAF", "UNCERTAIN"}

    arr = np.full((224, 224, 3), 120, dtype=np.uint8)
    out_arr = client.predict_frame(arr)
    assert out_arr.status in {"LEAF_DETECTED", "NON_LEAF", "UNCERTAIN"}

    batch = client.predict_batch([img_path, img_path], max_items=1)
    assert len(batch) == 1

    with ImageFrameSource(img_path) as src:
        pkts = list(src.frames())
        assert len(pkts) == 1
        assert pkts[0].rgb_image.mode == "RGB"


def test_sdk_video_file_replay(tmp_path: Path) -> None:
    video_path = tmp_path / "flight_sample.mp4"
    fourcc = cv2.VideoWriter_fourcc(*"mp4v")
    writer = cv2.VideoWriter(str(video_path), fourcc, 10.0, (224, 224))
    assert writer.isOpened()
    frame = np.zeros((224, 224, 3), dtype=np.uint8)
    frame[:, :] = (40, 140, 40)  # BGR green
    for _ in range(15):
        writer.write(frame)
    writer.release()

    client = LeafGuardClient(device="cpu")
    source = VideoFileFrameSource(video_path, sample_fps=5.0, max_frames=10)
    report = client.analyze_video(source)
    assert report.total_frames_read >= 5
    assert report.sampled_frames_processed >= 3
    assert report.sustained_fps > 0
    assert report.localization_supported is False


def test_network_camera_ssrf_and_drona_adapter() -> None:
    with pytest.raises(ValueError, match="Unsupported camera URL scheme"):
        validate_network_camera_url("file:///etc/passwd", allowlisted_hosts={"localhost"})

    with pytest.raises(PermissionError, match="not in the explicit allowlist"):
        validate_network_camera_url("http://169.254.169.254/latest", allowlisted_hosts={"192.168.1.50"})

    assert validate_network_camera_url("rtsp://192.168.1.50/stream", allowlisted_hosts={"192.168.1.50"})

    adapter = DronaCameraAdapter()
    with pytest.raises(NotImplementedError, match="Drona Aviation"):
        list(adapter.frames())
