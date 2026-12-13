# Changelog

## [2.1.0-pilot] - 2026-12-14
### Added
- **Artifact Integrity:** `artifacts/manifest.json` with SHA-256 verification and fail-closed loading in `ml/model.py`.
- **Reusable Python SDK (`leafguard_sdk/`):** `LeafGuardClient` (`predict_image`, `predict_frame`, `predict_batch`, `analyze_video`), `FrameSource` protocol (`ImageFrameSource`, `VideoFileFrameSource`, `WebcamFrameSource`, `DronaCameraAdapter`), and `pyproject.toml`.
- **Deterministic Knowledge Engine (`configs/knowledge_base.json`, `leafguard_sdk/knowledge.py`):** Source-linked ICAR/APEDA prevention & IPM guidance + safe recapture guidance for uncertain diagnoses.
- **Video & Advisory API:** `POST /api/v1/analyze-video`, `GET /api/v1/advisory/{canonical_label}`, `/health/live`, `/health/ready`, `X-Request-ID` middleware.
- **Modular Frontend:** Split into `AdvisoryPanel`, `VideoReplayPanel`, and `HistoryPanel` with `AbortController` request cancellation/timeouts and JSON report export.
- **Cloud & Deployment:** `ml/benchmark_candidates.py`, `ml/export_onnx.py`, `Dockerfile`, `.github/workflows/ci.yml`, `docs/PRODUCTION_AUDIT.md`, `docs/SECURITY_AUDIT.md`, `docs/DATASET_PROVENANCE.md`, `docs/DRONE_INTEGRATION.md`, `docs/ROLLBACK.md`.
- **Tests:** Added `tests/test_regression_security.py` and `tests/test_sdk_video.py` (19 total tests).

### Fixed
- Union-Find connected-component clustering for transitive near-duplicates in `ml/prepare_data.py`.
- Optional bounded `--preload-max-mb` and per-epoch resume checkpointing in `ml/train.py`.
- `Content-Length` pre-check, `UploadFile.close()`, animated/multi-frame and `<16px` image rejection, and sanitized `/health` errors in `backend/app/main.py`.

## [2.0.0] - 2026-12-12
- Expanded to 38 PlantVillage + 27 PlantDoc classes across 14 crops (`leafguard-mv3small-v2.0.0`).
- Added plain-background COCO object negatives and inline SVG favicon.
