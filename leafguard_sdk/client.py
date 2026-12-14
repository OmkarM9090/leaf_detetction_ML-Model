"""Reusable Python inference SDK independent of FastAPI and the React frontend."""

from __future__ import annotations

import time
from collections import Counter
from pathlib import Path
from typing import Any, Iterable

import numpy as np
from PIL import Image, ImageOps

from leafguard_sdk.framesource import FrameSource, VideoFileFrameSource, check_frame_quality
from leafguard_sdk.knowledge import KnowledgeEngine
from leafguard_sdk.schemas import (
    AdvisoryEntry,
    PredictionOutput,
    VideoAnalysisReport,
    VideoFrameObservation,
)
from ml.detector import detect_leaf_boxes, load_leaf_detector
from ml.model import InferenceBundle, load_inference_bundle, predict_pil_image


class LeafGuardClient:
    """High-level typed Python SDK for image, frame, batch, and video crop health screening."""

    def __init__(
        self,
        weights_path: Path | None = None,
        config_path: Path | None = None,
        labels_path: Path | None = None,
        thresholds_path: Path | None = None,
        manifest_path: Path | None = None,
        kb_path: Path | None = None,
        device: str = "cpu",
        verify_manifest: bool = True,
        allow_trusted_pkl: bool = False,
        enable_detector: bool = False,
        detector_weights_path: Path | None = None,
        detector_score_threshold: float = 0.35,
    ) -> None:
        self.device = device
        self.bundle: InferenceBundle = load_inference_bundle(
            weights_path=weights_path,
            config_path=config_path,
            labels_path=labels_path,
            thresholds_path=thresholds_path,
            manifest_path=manifest_path,
            device=device,
            verify_manifest=verify_manifest,
            allow_trusted_pkl=allow_trusted_pkl,
        )
        self.detector = (
            load_leaf_detector(weights_path=detector_weights_path, device=device)
            if enable_detector
            else None
        )
        self.detector_score_threshold = detector_score_threshold
        self.knowledge = KnowledgeEngine(kb_path=kb_path)

    def model_info(self) -> dict[str, Any]:
        """Return model metadata, supported classes, thresholds, and artifact digest."""
        return {
            "model_version": self.bundle.config["model_version"],
            "backbone": self.bundle.config["backbone"],
            "num_classes": self.bundle.config["num_disease_classes"],
            "supported_classes": self.bundle.labels["disease_classes"],
            "thresholds": self.bundle.thresholds,
            "artifact_sha256": self.bundle.artifact_sha256,
            "artifact_bytes": self.bundle.artifact_bytes,
            "localization_supported": self.detector is not None,
            "inference_mode": "detector_assisted" if self.detector is not None else "classifier_only",
            "knowledge_version": self.knowledge.version,
        }

    def get_advisory(self, canonical_label: str | None, lang: str = "en") -> AdvisoryEntry:
        """Retrieve verified agricultural guidance for a canonical condition label."""
        return self.knowledge.get_advisory(canonical_label, lang=lang)

    def predict_image(self, image: Path | str | Image.Image, include_advisory: bool = True) -> PredictionOutput:
        """Predict on a local image path or PIL Image (EXIF-transposed to RGB)."""
        if isinstance(image, (str, Path)):
            with Image.open(image) as im:
                rgb = ImageOps.exif_transpose(im).convert("RGB")
        elif isinstance(image, Image.Image):
            rgb = ImageOps.exif_transpose(image).convert("RGB")
        else:
            raise TypeError(f"Expected Path, str, or PIL.Image.Image, got {type(image).__name__}")

        t0 = time.perf_counter()
        warnings = check_frame_quality(rgb)
        raw = predict_pil_image(self.bundle, rgb, device=self.device)
        loc_boxes = (
            detect_leaf_boxes(
                self.detector,
                rgb,
                score_threshold=self.detector_score_threshold,
                device=self.device,
            )
            if self.detector is not None and raw.get("is_leaf") is not False
            else None
        )
        elapsed_ms = round((time.perf_counter() - t0) * 1000.0, 2)

        advisory: AdvisoryEntry | None = None
        if include_advisory:
            if raw["diagnosis_status"] == "SUPPORTED":
                advisory = self.knowledge.get_advisory(raw.get("canonical_label"))
            elif raw["status"] in {"LEAF_DETECTED", "UNCERTAIN"}:
                advisory = self.knowledge.get_uncertain_guidance(raw["reason"])

        return PredictionOutput(
            status=raw["status"],
            is_leaf=raw["is_leaf"],
            leaf_score=raw["leaf_score"],
            diagnosis_status=raw["diagnosis_status"],
            crop=raw.get("crop"),
            disease=raw.get("disease"),
            canonical_label=raw.get("canonical_label"),
            disease_score=raw.get("disease_score"),
            calibrated=raw.get("calibrated"),
            reason=raw["reason"],
            quality_warnings=warnings,
            model_version=self.bundle.config["model_version"],
            inference_ms=elapsed_ms,
            ood_distance=raw.get("ood_distance"),
            localization=loc_boxes,
            advisory=advisory,
            health_status=raw.get("health_status"),
            health_score=raw.get("health_score"),
        )

    def predict_frame(self, rgb_ndarray: np.ndarray, include_advisory: bool = True) -> PredictionOutput:
        """Predict on an explicit HxWx3 uint8 RGB numpy array."""
        if not isinstance(rgb_ndarray, np.ndarray) or rgb_ndarray.ndim != 3 or rgb_ndarray.shape[2] != 3:
            raise ValueError("Expected HxWx3 RGB numpy ndarray.")
        if rgb_ndarray.dtype != np.uint8:
            rgb_ndarray = np.clip(rgb_ndarray, 0, 255).astype(np.uint8)
        pil_rgb = Image.fromarray(rgb_ndarray, mode="RGB")
        return self.predict_image(pil_rgb, include_advisory=include_advisory)

    def predict_bgr_frame(self, bgr_ndarray: np.ndarray, include_advisory: bool = True) -> PredictionOutput:
        """Predict on an OpenCV HxWx3 uint8 BGR numpy array (converts BGR -> RGB)."""
        if not isinstance(bgr_ndarray, np.ndarray) or bgr_ndarray.ndim != 3 or bgr_ndarray.shape[2] != 3:
            raise ValueError("Expected HxWx3 BGR numpy ndarray.")
        rgb_ndarray = bgr_ndarray[:, :, ::-1].copy()
        return self.predict_frame(rgb_ndarray, include_advisory=include_advisory)

    def predict_batch(
        self,
        items: Iterable[Path | str | Image.Image],
        max_items: int = 64,
        include_advisory: bool = False,
    ) -> list[PredictionOutput]:
        """Bounded-memory sequential batch prediction."""
        results: list[PredictionOutput] = []
        for idx, item in enumerate(items):
            if idx >= max_items:
                break
            results.append(self.predict_image(item, include_advisory=include_advisory))
        return results

    def analyze_video(
        self,
        source: FrameSource | Path | str,
        sample_fps: float = 3.0,
        max_frames: int = 300,
    ) -> VideoAnalysisReport:
        """Process a FrameSource or recorded MP4 path deterministically and aggregate observations."""
        own_source = isinstance(source, (str, Path))
        fs: FrameSource = (
            VideoFileFrameSource(Path(source), sample_fps=sample_fps, max_frames=max_frames)
            if own_source
            else source  # type: ignore[assignment]
        )

        observations: list[VideoFrameObservation] = []
        status_counts: Counter[str] = Counter()
        condition_counts: Counter[str] = Counter()
        latencies: list[float] = []

        t_start = time.perf_counter()
        with fs:
            for pkt in fs.frames():
                pred = self.predict_image(pkt.rgb_image, include_advisory=False)
                status_counts[pred.status] += 1
                if pred.diagnosis_status == "SUPPORTED" and pred.canonical_label:
                    condition_counts[pred.canonical_label] += 1
                latencies.append(pred.inference_ms)
                observations.append(
                    VideoFrameObservation(
                        frame_id=pkt.frame_id,
                        timestamp_s=pkt.timestamp_s,
                        status=pred.status,
                        diagnosis_status=pred.diagnosis_status,
                        canonical_label=pred.canonical_label,
                        crop=pred.crop,
                        disease=pred.disease,
                        leaf_score=pred.leaf_score,
                        disease_score=pred.disease_score,
                        quality_warnings=pred.quality_warnings,
                        inference_ms=pred.inference_ms,
                    )
                )

        total_elapsed = max(1e-6, time.perf_counter() - t_start)
        arr = np.array(latencies, dtype=np.float32) if latencies else np.array([0.0], dtype=np.float32)
        total_read = getattr(fs, "total_frames_read", len(observations) + fs.dropped_frames)
        dominant = condition_counts.most_common(1)[0][0] if condition_counts else None

        return VideoAnalysisReport(
            source_name=fs.source_name,
            total_frames_read=int(total_read),
            sampled_frames_processed=len(observations),
            dropped_frames=int(fs.dropped_frames),
            status_counts=dict(status_counts),
            condition_counts=dict(condition_counts),
            dominant_condition=dominant,
            p50_ms=round(float(np.percentile(arr, 50)), 2),
            p95_ms=round(float(np.percentile(arr, 95)), 2),
            sustained_fps=round(len(observations) / total_elapsed, 2),
            observations=observations,
            localization_supported=False,
        )
