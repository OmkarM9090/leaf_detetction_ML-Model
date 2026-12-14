"""Regression and security tests using the real baseline artifact, manifest, and API boundaries."""

from __future__ import annotations

import asyncio
import io
import json
from pathlib import Path

import httpx
import pytest
from PIL import Image

from backend.app.main import app, state
from ml.model import ARTIFACTS_DIR, load_inference_bundle, predict_pil_image
from ml.prepare_data import SampleRecord, cluster_near_duplicates


def test_real_artifact_manifest_verification_and_fail_closed(tmp_path: Path) -> None:
    manifest_path = ARTIFACTS_DIR / "manifest.json"
    assert manifest_path.exists()
    artifact_name = json.loads(manifest_path.read_text(encoding="utf-8")).get("artifact_filename", "leafguard_mv3small.pt")
    weights_path = ARTIFACTS_DIR / artifact_name
    assert weights_path.exists()

    bundle = load_inference_bundle(weights_path=weights_path, manifest_path=manifest_path, device="cpu")
    assert bundle.config["num_disease_classes"] == 38

    res = predict_pil_image(bundle, Image.new("RGB", (224, 224), color=(50, 140, 50)), device="cpu")
    assert res["status"] in {"LEAF_DETECTED", "NON_LEAF", "UNCERTAIN"}

    # Tampered manifest SHA-256 must fail closed
    bad_manifest = tmp_path / "bad_manifest.json"
    data = json.loads(manifest_path.read_text(encoding="utf-8"))
    data["sha256"] = "0" * 64
    bad_manifest.write_text(json.dumps(data), encoding="utf-8")

    with pytest.raises(ValueError, match="SHA-256 mismatch"):
        load_inference_bundle(weights_path=weights_path, manifest_path=bad_manifest, device="cpu")


def test_health_live_ready_and_sanitized_degraded_error() -> None:
    async def _run() -> None:
        orig_bundle = state.bundle
        orig_err = state.load_error
        state.bundle = None
        state.load_error = "SensitiveInternalPath: C:\\secret\\traceback"
        try:
            async with httpx.AsyncClient(transport=httpx.ASGITransport(app=app), base_url="http://test") as client:
                live = await client.get("/health/live")
                assert live.status_code == 200
                assert "X-Request-ID" in live.headers

                ready = await client.get("/health/ready")
                assert ready.status_code == 503
                assert ready.json()["model_ready"] is False

                health = await client.get("/health")
                assert health.status_code == 200
                assert health.json()["error"] == "model_unavailable"
                assert "SensitiveInternalPath" not in health.text
        finally:
            state.bundle = orig_bundle
            state.load_error = orig_err

    asyncio.run(_run())


def test_api_rejects_tiny_animated_and_oversized_content_length() -> None:
    bundle = load_inference_bundle(device="cpu")

    async def _run() -> None:
        orig_bundle = state.bundle
        state.bundle = bundle
        try:
            async with httpx.AsyncClient(transport=httpx.ASGITransport(app=app), base_url="http://test") as client:
                # 1x1 degenerate image -> 400 INVALID_IMAGE
                tiny_buf = io.BytesIO()
                Image.new("RGB", (8, 8), color=(0, 128, 0)).save(tiny_buf, format="PNG")
                r_tiny = await client.post(
                    "/api/v1/predict",
                    files={"image": ("tiny.png", io.BytesIO(tiny_buf.getvalue()), "image/png")},
                )
                assert r_tiny.status_code == 400
                assert r_tiny.json()["status"] == "INVALID_IMAGE"

                # Animated WebP -> 400 INVALID_IMAGE
                anim_buf = io.BytesIO()
                f1 = Image.new("RGB", (64, 64), color=(10, 120, 10))
                f2 = Image.new("RGB", (64, 64), color=(20, 140, 20))
                f1.save(anim_buf, format="WEBP", save_all=True, append_images=[f2], duration=100, loop=0)
                r_anim = await client.post(
                    "/api/v1/predict",
                    files={"image": ("anim.webp", io.BytesIO(anim_buf.getvalue()), "image/webp")},
                )
                assert r_anim.status_code == 400
                assert r_anim.json()["status"] == "INVALID_IMAGE"

                # Oversized Content-Length -> 413
                r_big = await client.post(
                    "/api/v1/predict",
                    headers={"Content-Length": str(15 * 1024 * 1024)},
                    files={"image": ("big.jpg", io.BytesIO(b"\xff\xd8\xff\xe0"), "image/jpeg")},
                )
                assert r_big.status_code == 413
        finally:
            state.bundle = orig_bundle

    asyncio.run(_run())


def test_transitive_near_duplicate_union_find() -> None:
    def _rec(sid: str, phash: str, gid: str) -> SampleRecord:
        return SampleRecord(
            sample_id=sid,
            path=f"{sid}.jpg",
            raw_path=f"{sid}.jpg",
            source="test",
            source_revision="1",
            source_label="a",
            canonical_label="a",
            leaf_label=1,
            disease_label=0,
            group_id=gid,
            split="pending",
            review_status="ok",
            sha256=sid,
            phash=phash,
            width=100,
            height=100,
        )

    # A=0x0000 (0 bits), B=0x000f (4 bits from A), C=0x00ff (4 bits from B, 8 bits from A)
    recs = [
        _rec("a", "0000000000000000", "g_a"),
        _rec("b", "000000000000000f", "g_b"),
        _rec("c", "00000000000000ff", "g_c"),
    ]
    cluster_near_duplicates(recs, threshold=4)
    assert recs[0].group_id == recs[1].group_id == recs[2].group_id
