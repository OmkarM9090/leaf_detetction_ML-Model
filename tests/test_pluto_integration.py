"""Automated tests for PlutoCamFrameSource, BGR-to-RGB parity, detector mode, and .pkl compatibility."""

from __future__ import annotations

import io
import sys
from pathlib import Path
from unittest.mock import patch

import numpy as np
import pytest
from PIL import Image

from leafguard_sdk import LeafGuardClient, PlutoCamFrameSource, check_pluto_prerequisites
from leafguard_sdk.pluto_camera import _read_exact_bytes
from ml.model import ARTIFACTS_DIR


def test_bgr_to_rgb_conversion_parity() -> None:
    client = LeafGuardClient(enable_detector=False)
    rgb = np.zeros((224, 224, 3), dtype=np.uint8)
    rgb[:, :, 0] = 35
    rgb[:, :, 1] = 160
    rgb[:, :, 2] = 45
    bgr = rgb[:, :, ::-1].copy()

    out_rgb = client.predict_frame(rgb, include_advisory=False)
    out_bgr = client.predict_bgr_frame(bgr, include_advisory=False)
    assert out_rgb.status == out_bgr.status
    assert out_rgb.leaf_score == out_bgr.leaf_score
    assert out_rgb.diagnosis_status == out_bgr.diagnosis_status
    assert out_rgb.canonical_label == out_bgr.canonical_label


def test_pkl_artifact_refuses_untrusted_and_matches_pt() -> None:
    pkl_path = ARTIFACTS_DIR / "leafguard_effb0_state.pkl"
    if not pkl_path.exists():
        pytest.skip("leafguard_effb0_state.pkl not generated")

    with pytest.raises(ValueError, match="allow_trusted_pkl"):
        LeafGuardClient(weights_path=pkl_path, verify_manifest=False, allow_trusted_pkl=False)

    pt_client = LeafGuardClient(enable_detector=False)
    pkl_client = LeafGuardClient(
        weights_path=pkl_path,
        verify_manifest=False,
        allow_trusted_pkl=True,
        enable_detector=False,
    )
    img = Image.new("RGB", (224, 224), color=(55, 145, 50))
    r_pt = pt_client.predict_image(img, include_advisory=False)
    r_pkl = pkl_client.predict_image(img, include_advisory=False)
    assert r_pt.status == r_pkl.status
    assert r_pt.leaf_score == r_pkl.leaf_score
    assert r_pt.health_status == r_pkl.health_status
    assert r_pt.diagnosis_status == r_pkl.diagnosis_status


def test_detector_assisted_mode_loads_real_ssdlite() -> None:
    det_path = ARTIFACTS_DIR / "leafguard_ssdlite_leaf.pt"
    if not det_path.exists():
        pytest.skip("leafguard_ssdlite_leaf.pt not present")
    client = LeafGuardClient(enable_detector=True)
    assert client.model_info()["localization_supported"] is True
    assert client.model_info()["inference_mode"] == "detector_assisted"
    img = Image.new("RGB", (320, 320), color=(40, 125, 40))
    res = client.predict_image(img, include_advisory=False)
    assert res.localization is None or isinstance(res.localization, list)


def test_missing_pluto_prerequisites_fail_clearly() -> None:
    with patch("leafguard_sdk.pluto_camera.shutil.which", return_value=None):
        with pytest.raises(FileNotFoundError, match="plutocam"):
            check_pluto_prerequisites()

    def only_pluto(name: str) -> str | None:
        return "/usr/bin/plutocam" if name == "plutocam" else None

    with patch("leafguard_sdk.pluto_camera.shutil.which", side_effect=only_pluto):
        with pytest.raises(FileNotFoundError, match="ffmpeg"):
            check_pluto_prerequisites()


def test_read_exact_bytes_handles_partial_chunks_and_eof() -> None:
    class ChunkedStream:
        def __init__(self, chunks: list[bytes]) -> None:
            self._chunks = list(chunks)

        def read(self, n: int) -> bytes:
            if not self._chunks:
                return b""
            c = self._chunks.pop(0)
            if len(c) > n:
                self._chunks.insert(0, c[n:])
                return c[:n]
            return c

    stream = ChunkedStream([b"\x01\x02", b"\x03\x04\x05", b"\x06"])
    assert _read_exact_bytes(stream, 6) == (b"\x01\x02\x03\x04\x05\x06", False)
    assert _read_exact_bytes(ChunkedStream([b"\x01\x02"]), 6) == (None, True)
    assert _read_exact_bytes(ChunkedStream([]), 6) == (None, False)


def test_pluto_simulated_subprocess_stream_and_cleanup() -> None:
    w, h = 64, 64
    # Simulated producer emits 3 paced BGR frames (B=10, G=180, R=40)
    producer_code = (
        "import sys, time; "
        f"frame = bytes([10, 180, 40] * ({w} * {h})); "
        "[ (sys.stdout.buffer.write(frame), sys.stdout.buffer.flush(), time.sleep(0.06)) for _ in range(3) ]"
    )
    passthrough_code = (
        "import sys\n"
        f"chunk = {w * h * 3}\n"
        "buf, out = sys.stdin.buffer, sys.stdout.buffer\n"
        "while True:\n"
        "    d = buf.read(chunk)\n"
        "    if not d: break\n"
        "    out.write(d); out.flush()\n"
    )
    with PlutoCamFrameSource(
        width=w,
        height=h,
        scale_output=False,
        sample_fps=50.0,
        max_frames=3,
        frame_timeout_s=3.0,
        max_reconnects=0,
        plutocam_cmd=[sys.executable, "-c", producer_code],
        ffmpeg_cmd=[sys.executable, "-c", passthrough_code],
    ) as cam:
        pkts = list(cam.frames())
    assert len(pkts) == 3
    arr = np.asarray(pkts[0].rgb_image)
    assert arr.shape == (h, w, 3)
    # BGR(10, 180, 40) -> RGB(40, 180, 10)
    assert tuple(arr[0, 0].tolist()) == (40, 180, 10)
    assert cam._pluto_proc is None and cam._ffmpeg_proc is None


def test_pluto_stream_timeout_and_reconnect_exhaustion() -> None:
    sleep_code = "import time; time.sleep(5)"
    with pytest.raises(RuntimeError, match="Pluto camera stream interrupted"):
        with PlutoCamFrameSource(
            width=64,
            height=64,
            scale_output=False,
            frame_timeout_s=0.3,
            max_reconnects=1,
            reconnect_backoff_s=0.1,
            plutocam_cmd=[sys.executable, "-c", sleep_code],
            ffmpeg_cmd=[sys.executable, "-c", sleep_code],
        ) as cam:
            list(cam.frames())
