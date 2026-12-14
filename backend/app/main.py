"""FastAPI backend for LeafGuard AI screening and disease classification."""

from __future__ import annotations

import asyncio
import io
import json
import logging
import os
import tempfile
import time
import uuid
from contextlib import asynccontextmanager
from dataclasses import asdict
from pathlib import Path
from typing import Any

import numpy as np
from fastapi import FastAPI, File, HTTPException, Request, UploadFile
from fastapi.middleware.cors import CORSMiddleware
from fastapi.responses import JSONResponse
from fastapi.staticfiles import StaticFiles
from PIL import Image, ImageFile, ImageOps
from pydantic import BaseModel

from leafguard_sdk.framesource import VideoFileFrameSource, check_frame_quality
from leafguard_sdk.knowledge import KnowledgeEngine

from ml.detector import detect_leaf_boxes, load_leaf_detector
from ml.model import (
    ARTIFACTS_DIR,
    ROOT_DIR,
    InferenceBundle,
    load_inference_bundle,
    load_labels_config,
    load_model_config,
    predict_pil_image,
)

Image.MAX_IMAGE_PIXELS = 20_000_000
ImageFile.LOAD_TRUNCATED_IMAGES = False

logger = logging.getLogger("leafguard.api")
if not logger.handlers:
    logging.basicConfig(level=logging.INFO, format="%(asctime)s %(levelname)s %(name)s %(message)s")

MAX_UPLOAD_BYTES = 10 * 1024 * 1024  # 10 MiB
MAX_VIDEO_BYTES = 50 * 1024 * 1024   # 50 MiB
MIN_IMAGE_DIM = 16
MAX_CONCURRENT_INFERENCE = int(os.getenv("LEAFGUARD_MAX_CONCURRENCY", "4"))
DEFAULT_DEVICE = os.getenv("LEAFGUARD_DEVICE", "cpu")
EVAL_REPORT_PATH = ROOT_DIR / "reports" / "evaluation_report.json"
FRONTEND_DIST_DIR = ROOT_DIR / "frontend" / "dist"


class PredictionResponse(BaseModel):
    status: str
    is_leaf: bool | None
    leaf_score: float | None
    health_status: str | None = None
    health_score: float | None = None
    diagnosis_status: str
    crop: str | None = None
    disease: str | None = None
    canonical_label: str | None = None
    disease_score: float | None = None
    calibrated: dict[str, Any] | None = None
    reason: str
    quality_warnings: list[str]
    model_version: str
    inference_ms: float
    localization: list[dict[str, Any]] | None = None
    advisory: dict[str, Any] | None = None


class AppState:
    def __init__(self) -> None:
        self.bundle: InferenceBundle | None = None
        self.detector: Any | None = None
        self.knowledge: KnowledgeEngine = KnowledgeEngine()
        self.load_error: str | None = None
        self.device: str = DEFAULT_DEVICE
        self.semaphore = asyncio.Semaphore(MAX_CONCURRENT_INFERENCE)


state = AppState()


def _warmup_bundle(bundle: InferenceBundle, device: str) -> None:
    dummy = Image.new("RGB", (224, 224), color=(120, 140, 110))
    predict_pil_image(bundle, dummy, device=device)


@asynccontextmanager
async def lifespan(_app: FastAPI):
    weights_env = os.getenv("LEAFGUARD_WEIGHTS_PATH")
    manifest_file = ARTIFACTS_DIR / "manifest.json"
    default_name = "leafguard_mv3small.pt"
    if not weights_env and manifest_file.exists():
        try:
            default_name = json.loads(manifest_file.read_text(encoding="utf-8")).get("artifact_filename", default_name)
        except Exception:
            pass
    weights_path = Path(weights_env) if weights_env else (ARTIFACTS_DIR / default_name)
    try:
        bundle = load_inference_bundle(weights_path=weights_path, device=state.device)
        _warmup_bundle(bundle, state.device)
        state.bundle = bundle
        state.detector = load_leaf_detector(device=state.device)
        state.load_error = None
        logger.info("model_loaded version=%s sha256=%s det=%s", bundle.config["model_version"], bundle.artifact_sha256[:12], state.detector is not None)
    except Exception as exc:
        state.bundle = None
        state.detector = None
        state.load_error = f"{type(exc).__name__}: {exc}"
        logger.error("model_load_failed error=%s", state.load_error)
    yield
    state.bundle = None
    state.detector = None


app = FastAPI(
    title="LeafGuard AI",
    version="1.0.0",
    description="Compact MobileNetV3-Small leaf screening and supported plant disease classification API.",
    lifespan=lifespan,
)

allowed_origins = os.getenv(
    "LEAFGUARD_CORS_ORIGINS",
    "http://localhost:5173,http://127.0.0.1:5173,http://localhost:8000,http://127.0.0.1:8000",
).split(",")

app.add_middleware(
    CORSMiddleware,
    allow_origins=[o.strip() for o in allowed_origins if o.strip()],
    allow_credentials=False,
    allow_methods=["GET", "POST"],
    allow_headers=["*"],
)


@app.middleware("http")
async def request_id_middleware(request: Request, call_next):
    req_id = request.headers.get("X-Request-ID") or str(uuid.uuid4())
    request.state.request_id = req_id
    response = await call_next(request)
    response.headers["X-Request-ID"] = req_id
    return response


def _check_magic_bytes(raw: bytes) -> bool:
    is_jpeg = raw[:3] == b"\xff\xd8\xff"
    is_png = raw[:8] == b"\x89PNG\r\n\x1a\n"
    is_webp = raw[:4] == b"RIFF" and raw[8:12] == b"WEBP"
    return is_jpeg or is_png or is_webp


def _decode_safe_rgb(raw: bytes) -> tuple[Image.Image, list[str]]:
    if len(raw) == 0:
        raise ValueError("Uploaded file is empty.")
    if len(raw) > MAX_UPLOAD_BYTES:
        raise OverflowError("Uploaded file exceeds 10 MiB limit.")
    if not _check_magic_bytes(raw):
        raise ValueError("Unsupported image format. Allowed formats: JPEG, PNG, WebP.")

    with Image.open(io.BytesIO(raw)) as im:
        im.verify()
    with Image.open(io.BytesIO(raw)) as im:
        if getattr(im, "is_animated", False) or getattr(im, "n_frames", 1) > 1:
            raise ValueError("Animated or multi-frame images are not supported.")
        im.load()
        im = ImageOps.exif_transpose(im)
        rgb = im.convert("RGB")

    if min(rgb.size) < MIN_IMAGE_DIM:
        raise ValueError(f"Image too small ({rgb.width}x{rgb.height}); minimum dimension is {MIN_IMAGE_DIM}px.")

    warnings: list[str] = []
    if min(rgb.size) < 128:
        warnings.append(f"Low image resolution ({rgb.width}x{rgb.height}); predictions may be less reliable.")
    gray = np.asarray(rgb.convert("L"), dtype=np.float32)
    mean_luma = float(gray.mean())
    if mean_luma < 35.0:
        warnings.append("Image appears underexposed (very dark).")
    elif mean_luma > 235.0:
        warnings.append("Image appears overexposed (very bright).")
    # Simple edge-energy blur check (never rejects brown/dry leaves)
    gx = np.abs(np.diff(gray, axis=1)).mean()
    gy = np.abs(np.diff(gray, axis=0)).mean()
    if (gx + gy) < 3.0:
        warnings.append("Image appears blurry or low-detail.")

    return rgb, warnings


@app.get("/health/live")
def health_live() -> dict[str, str]:
    return {"status": "alive"}


@app.get("/health/ready")
def health_ready() -> JSONResponse:
    ready = state.bundle is not None
    return JSONResponse(
        status_code=200 if ready else 503,
        content={"status": "ready" if ready else "unavailable", "model_ready": ready},
    )


@app.get("/health")
def health() -> dict[str, Any]:
    cfg = load_model_config()
    ready = state.bundle is not None
    return {
        "status": "ok" if ready else "degraded",
        "model_ready": ready,
        "leaf_head_ready": ready,
        "disease_head_ready": ready,
        "device": state.device,
        "model_version": cfg["model_version"],
        "error": None if ready else "model_unavailable",
    }


@app.get("/api/v1/model-info")
def model_info() -> dict[str, Any]:
    cfg = load_model_config()
    labels = load_labels_config()
    return {
        "model_version": cfg["model_version"],
        "backbone": cfg["backbone"],
        "weights_source": cfg["weights"],
        "model_ready": state.bundle is not None,
        "localization_supported": state.detector is not None,
        "classification_mode": "whole_image_single_dominant_leaf",
        "supported_classes": labels["disease_classes"],
        "preprocessing": cfg["preprocessing"],
        "thresholds": state.bundle.thresholds if state.bundle else None,
        "artifact_bytes": state.bundle.artifact_bytes if state.bundle else None,
        "artifact_sha256": state.bundle.artifact_sha256 if state.bundle else None,
        "disclaimer": (
            "Visual screening estimate only, not a laboratory diagnosis. "
            "Unknown crops/diseases and non-leaf objects are rejected or marked uncertain."
        ),
    }


@app.get("/api/v1/evaluation")
def evaluation() -> dict[str, Any]:
    if not EVAL_REPORT_PATH.exists():
        return {"available": False, "reason": "Evaluation report not generated yet."}
    with EVAL_REPORT_PATH.open("r", encoding="utf-8") as f:
        data = json.load(f)
    return {"available": True, **data}


@app.post("/api/v1/predict", response_model=PredictionResponse)
async def predict(request: Request, image: UploadFile = File(...)) -> JSONResponse:
    t0 = time.perf_counter()
    req_id = getattr(request.state, "request_id", "-")
    cfg = load_model_config()

    content_len = request.headers.get("content-length")
    if content_len and content_len.isdigit() and int(content_len) > (MAX_UPLOAD_BYTES + 8192):
        await image.close()
        raise HTTPException(status_code=413, detail="Uploaded payload exceeds 10 MiB limit.")

    if state.bundle is None:
        await image.close()
        return JSONResponse(
            status_code=503,
            content=PredictionResponse(
                status="MODEL_UNAVAILABLE",
                is_leaf=None,
                leaf_score=None,
                diagnosis_status="UNAVAILABLE",
                reason="Trained model artifact is not loaded.",
                quality_warnings=[],
                model_version=cfg["model_version"],
                inference_ms=round((time.perf_counter() - t0) * 1000.0, 2),
            ).model_dump(),
        )

    try:
        raw = await image.read(MAX_UPLOAD_BYTES + 1)
    finally:
        await image.close()

    try:
        rgb, quality_warnings = _decode_safe_rgb(raw)
    except OverflowError as exc:
        raise HTTPException(status_code=413, detail=str(exc)) from exc
    except Image.DecompressionBombError:
        return JSONResponse(
            status_code=400,
            content=PredictionResponse(
                status="INVALID_IMAGE",
                is_leaf=None,
                leaf_score=None,
                diagnosis_status="NOT_APPLICABLE",
                reason="Image exceeds maximum allowed pixel count (20 MP).",
                quality_warnings=[],
                model_version=cfg["model_version"],
                inference_ms=round((time.perf_counter() - t0) * 1000.0, 2),
            ).model_dump(),
        )
    except Exception as exc:
        logger.warning("invalid_upload req_id=%s err=%s", req_id, type(exc).__name__)
        return JSONResponse(
            status_code=400,
            content=PredictionResponse(
                status="INVALID_IMAGE",
                is_leaf=None,
                leaf_score=None,
                diagnosis_status="NOT_APPLICABLE",
                reason=f"Invalid or unsupported image: {exc}",
                quality_warnings=[],
                model_version=cfg["model_version"],
                inference_ms=round((time.perf_counter() - t0) * 1000.0, 2),
            ).model_dump(),
        )

    async with state.semaphore:
        result = predict_pil_image(state.bundle, rgb, state.device)
        loc_boxes = (
            detect_leaf_boxes(state.detector, rgb, device=state.device)
            if state.detector is not None and result.get("is_leaf") is not False
            else None
        )

    elapsed_ms = round((time.perf_counter() - t0) * 1000.0, 2)
    advisory_dict: dict[str, Any] | None = None
    if result["diagnosis_status"] == "SUPPORTED":
        advisory_dict = asdict(state.knowledge.get_advisory(result.get("canonical_label")))
    elif result["status"] in {"LEAF_DETECTED", "UNCERTAIN"}:
        advisory_dict = asdict(state.knowledge.get_uncertain_guidance(result["reason"]))

    logger.info(
        "predict req_id=%s status=%s diag=%s ms=%.2f",
        req_id,
        result["status"],
        result["diagnosis_status"],
        elapsed_ms,
    )
    resp = PredictionResponse(
        status=result["status"],
        is_leaf=result["is_leaf"],
        leaf_score=result["leaf_score"],
        health_status=result.get("health_status"),
        health_score=result.get("health_score"),
        diagnosis_status=result["diagnosis_status"],
        crop=result.get("crop"),
        disease=result.get("disease"),
        canonical_label=result.get("canonical_label"),
        disease_score=result.get("disease_score"),
        calibrated=result.get("calibrated"),
        reason=result["reason"],
        quality_warnings=quality_warnings,
        model_version=state.bundle.config["model_version"],
        inference_ms=elapsed_ms,
        localization=loc_boxes,
        advisory=advisory_dict,
    )
    return JSONResponse(status_code=200, content=resp.model_dump())


@app.get("/api/v1/advisory/{canonical_label}")
def get_advisory(canonical_label: str, lang: str = "en") -> dict[str, Any]:
    return asdict(state.knowledge.get_advisory(canonical_label, lang=lang))


@app.post("/api/v1/analyze-video")
async def analyze_video(
    request: Request,
    video: UploadFile = File(...),
    sample_fps: float = 3.0,
    max_frames: int = 120,
) -> JSONResponse:
    if state.bundle is None:
        return JSONResponse(status_code=503, content={"status": "MODEL_UNAVAILABLE", "reason": "Model not loaded."})

    content_len = request.headers.get("content-length")
    if content_len and content_len.isdigit() and int(content_len) > (MAX_VIDEO_BYTES + 8192):
        await video.close()
        raise HTTPException(status_code=413, detail="Uploaded video exceeds 50 MiB limit.")

    try:
        raw = await video.read(MAX_VIDEO_BYTES + 1)
    finally:
        await video.close()

    if len(raw) == 0:
        return JSONResponse(status_code=400, content={"status": "INVALID_VIDEO", "reason": "Uploaded video is empty."})
    if len(raw) > MAX_VIDEO_BYTES:
        raise HTTPException(status_code=413, detail="Uploaded video exceeds 50 MiB limit.")

    suffix = Path(video.filename or "clip.mp4").suffix.lower()
    if suffix not in {".mp4", ".avi", ".mov", ".mkv", ".webm"}:
        return JSONResponse(status_code=400, content={"status": "INVALID_VIDEO", "reason": "Unsupported video extension."})

    tmp_path: Path | None = None
    try:
        with tempfile.NamedTemporaryFile(suffix=suffix, delete=False) as tmp:
            tmp.write(raw)
            tmp_path = Path(tmp.name)

        src = VideoFileFrameSource(tmp_path, sample_fps=min(10.0, max(0.5, sample_fps)), max_frames=min(300, max(1, max_frames)))
        observations: list[dict[str, Any]] = []
        status_counts: dict[str, int] = {}
        condition_counts: dict[str, int] = {}
        latencies: list[float] = []

        t_start = time.perf_counter()
        async with state.semaphore:
            with src:
                for pkt in src.frames():
                    t_f = time.perf_counter()
                    warnings = check_frame_quality(pkt.rgb_image)
                    res = predict_pil_image(state.bundle, pkt.rgb_image, device=state.device)
                    ms = round((time.perf_counter() - t_f) * 1000.0, 2)
                    latencies.append(ms)
                    status_counts[res["status"]] = status_counts.get(res["status"], 0) + 1
                    if res["diagnosis_status"] == "SUPPORTED" and res.get("canonical_label"):
                        lbl = str(res["canonical_label"])
                        condition_counts[lbl] = condition_counts.get(lbl, 0) + 1
                    observations.append(
                        {
                            "frame_id": pkt.frame_id,
                            "timestamp_s": pkt.timestamp_s,
                            "status": res["status"],
                            "diagnosis_status": res["diagnosis_status"],
                            "canonical_label": res.get("canonical_label"),
                            "crop": res.get("crop"),
                            "disease": res.get("disease"),
                            "leaf_score": res["leaf_score"],
                            "disease_score": res.get("disease_score"),
                            "quality_warnings": warnings,
                            "inference_ms": ms,
                        }
                    )

        elapsed = max(1e-6, time.perf_counter() - t_start)
        arr = np.array(latencies, dtype=np.float32) if latencies else np.array([0.0], dtype=np.float32)
        dominant = max(condition_counts, key=condition_counts.get) if condition_counts else None
        return JSONResponse(
            status_code=200,
            content={
                "source_name": video.filename or "uploaded_video",
                "total_frames_read": src.total_frames_read,
                "sampled_frames_processed": len(observations),
                "dropped_frames": src.dropped_frames,
                "status_counts": status_counts,
                "condition_counts": condition_counts,
                "dominant_condition": dominant,
                "p50_ms": round(float(np.percentile(arr, 50)), 2),
                "p95_ms": round(float(np.percentile(arr, 95)), 2),
                "sustained_fps": round(len(observations) / elapsed, 2),
                "localization_supported": False,
                "observations": observations,
            },
        )
    except Exception as exc:
        return JSONResponse(status_code=400, content={"status": "INVALID_VIDEO", "reason": f"Failed to decode video: {type(exc).__name__}"})
    finally:
        if tmp_path is not None and tmp_path.exists():
            tmp_path.unlink(missing_ok=True)


if FRONTEND_DIST_DIR.exists():
    app.mount("/", StaticFiles(directory=str(FRONTEND_DIST_DIR), html=True), name="frontend")
