"""Immutable typed schemas for LeafGuard SDK, video replay, and advisory output."""

from __future__ import annotations

from dataclasses import dataclass, field
from typing import Any

from PIL import Image


@dataclass(frozen=True)
class FramePacket:
    """Single decoded RGB frame with monotonic timing and provenance."""

    frame_id: int
    timestamp_s: float
    source_name: str
    rgb_image: Image.Image
    width: int
    height: int
    metadata: dict[str, Any] = field(default_factory=dict)


@dataclass(frozen=True)
class AdvisoryEntry:
    """Deterministic, source-linked agricultural guidance entry."""

    canonical_label: str
    review_status: str
    disease_name: str
    crop: str
    symptoms: list[str]
    risk_factors: list[str]
    prevention: list[str]
    ipm_management: list[str]
    next_steps: list[str]
    expert_confirmation_needed: bool
    applicable_region: str
    sources: list[dict[str, str]]
    review_date: str
    disclaimer: str


@dataclass(frozen=True)
class PredictionOutput:
    """Structured single-image or single-frame inference result."""

    status: str
    is_leaf: bool | None
    leaf_score: float | None
    diagnosis_status: str
    crop: str | None
    disease: str | None
    canonical_label: str | None
    disease_score: float | None
    calibrated: dict[str, Any] | None
    reason: str
    quality_warnings: list[str]
    model_version: str
    inference_ms: float
    ood_distance: float | None = None
    localization: list[dict[str, Any]] | None = None
    advisory: AdvisoryEntry | None = None
    health_status: str | None = None
    health_score: float | None = None


@dataclass(frozen=True)
class VideoFrameObservation:
    """Per-sampled-frame observation in a video or camera stream."""

    frame_id: int
    timestamp_s: float
    status: str
    diagnosis_status: str
    canonical_label: str | None
    crop: str | None
    disease: str | None
    leaf_score: float | None
    disease_score: float | None
    quality_warnings: list[str]
    inference_ms: float


@dataclass(frozen=True)
class VideoAnalysisReport:
    """Aggregated summary of a recorded video or live stream segment."""

    source_name: str
    total_frames_read: int
    sampled_frames_processed: int
    dropped_frames: int
    status_counts: dict[str, int]
    condition_counts: dict[str, int]
    dominant_condition: str | None
    p50_ms: float
    p95_ms: float
    sustained_fps: float
    observations: list[VideoFrameObservation]
    localization_supported: bool = False
