"""API tests for health, model-info, malformed uploads, unavailable model, and inference."""

from __future__ import annotations

import asyncio
import io
from pathlib import Path

import httpx
from PIL import Image

from backend.app.main import app, state
from ml.model import LeafGuardModel, load_inference_bundle, load_model_config, save_inference_artifact


async def _get(path: str) -> httpx.Response:
    async with httpx.AsyncClient(transport=httpx.ASGITransport(app=app), base_url="http://test") as client:
        return await client.get(path)


async def _post_file(path: str, filename: str, data: bytes, content_type: str) -> httpx.Response:
    async with httpx.AsyncClient(transport=httpx.ASGITransport(app=app), base_url="http://test") as client:
        return await client.post(path, files={"image": (filename, io.BytesIO(data), content_type)})


def test_health_and_model_info() -> None:
    r = asyncio.run(_get("/health"))
    assert r.status_code == 200
    body = r.json()
    assert "model_ready" in body
    assert "leaf_head_ready" in body
    assert "disease_head_ready" in body

    info = asyncio.run(_get("/api/v1/model-info"))
    assert info.status_code == 200
    assert info.json()["localization_supported"] is False
    assert len(info.json()["supported_classes"]) == load_model_config()["num_disease_classes"]


def test_predict_handles_unavailable_model() -> None:
    orig_bundle = state.bundle
    state.bundle = None
    try:
        buf = io.BytesIO()
        Image.new("RGB", (224, 224), color=(50, 120, 50)).save(buf, format="JPEG")
        r = asyncio.run(_post_file("/api/v1/predict", "leaf.jpg", buf.getvalue(), "image/jpeg"))
        assert r.status_code == 503
        assert r.json()["status"] == "MODEL_UNAVAILABLE"
    finally:
        state.bundle = orig_bundle


def test_predict_rejects_malformed_upload_and_runs_inference(tmp_path: Path) -> None:
    weights_file = tmp_path / "temp.pt"
    cfg = load_model_config()
    model = LeafGuardModel(
        num_disease_classes=cfg["num_disease_classes"],
        hidden_dim=cfg["hidden_dim"],
        pretrained=False,
        backbone=cfg.get("backbone", "mobilenet_v3_small"),
    )
    save_inference_artifact(model, weights_file)
    bundle = load_inference_bundle(weights_path=weights_file, device="cpu")

    orig_bundle = state.bundle
    state.bundle = bundle
    try:
        r = asyncio.run(_post_file("/api/v1/predict", "bad.txt", b"not an image", "text/plain"))
        assert r.status_code == 400
        assert r.json()["status"] == "INVALID_IMAGE"

        buf = io.BytesIO()
        Image.new("RGB", (224, 224), color=(40, 150, 50)).save(buf, format="JPEG")
        ok = asyncio.run(_post_file("/api/v1/predict", "leaf.jpg", buf.getvalue(), "image/jpeg"))
        assert ok.status_code == 200
        data = ok.json()
        assert data["status"] in {"LEAF_DETECTED", "NON_LEAF", "UNCERTAIN"}
        assert data["localization"] is None
    finally:
        state.bundle = orig_bundle
