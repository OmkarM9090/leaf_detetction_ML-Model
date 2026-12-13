# LeafGuard AI — Production Pilot Status

**Last Updated:** 2026-12-14  
**Branch:** `production-upgrade`  
**Status:** Production Pilot Release Candidate Complete (Remote Colab GPU benchmarking in Phase 3 blocked on `BLK-001` CPU-only Colab runtime; live Drona camera hardware integration deferred to P2 discovery `BLK-002`)

## Preserved Baseline Model (`artifacts/leafguard_mv3small.pt`)
- **Model Version:** `leafguard-mv3small-v2.0.0` (38 classes across 14 crops)
- **Artifact Size:** `4,837,442` bytes (`4.613 MB`), SHA-256 `db5aa34cd610d7fe1af6e3219450e5d52174bfc52e9c2d041f4536ac424ee1c2`
- **Manifest Verification:** Enforced fail-closed via `artifacts/manifest.json`
- **Controlled Holdout (`test_controlled`, n=888):** Leaf recall `99.86%`, Strict neg rejection `100.0%`, Hard neg rejection `100.0%`, Disease macro-F1 `93.83%` (coverage `94.26%`, e2e acc `88.94%`)
- **PlantDoc Field Holdout (`test_field`, n=222):** Leaf recall `98.65%`, Disease macro-F1 `52.20%` (coverage `45.05%`, e2e acc `28.83%`)
- **CPU Latency:** `p50 = 12.09 ms`, `p95 = 15.12 ms`

## Completed Production Pilot Upgrades
- **Phase 0 & 1:** `production-upgrade` branch, production audit (`docs/PRODUCTION_AUDIT.md`), fail-closed manifest SHA-256 verification, `/health/live` & `/health/ready`, sanitized `/health`, `X-Request-ID`, `Content-Length` pre-check, animated/tiny `<16px` rejection, Union-Find transitive duplicate clustering, bounded `--preload-max-mb` + `--resume` training.
- **Phase 2:** `docs/DATASET_PROVENANCE.md`, `configs/indian_crops_taxonomy.json`, `ml/benchmark_candidates.py`, updated `notebooks/train_colab.ipynb`.
- **Phase 4:** `leafguard_sdk` reusable Python package (`LeafGuardClient`, `FrameSource`, `ImageFrameSource`, `VideoFileFrameSource`, `WebcamFrameSource`, `DronaCameraAdapter`, SSRF URL guard), `examples/`, `docs/DRONE_INTEGRATION.md`, `POST /api/v1/analyze-video`.
- **Phase 5:** `configs/knowledge_base.json` + `KnowledgeEngine` (ICAR/APEDA-cited IPM guidance + safe recapture for uncertain), `GET /api/v1/advisory/{canonical_label}`, modular React UI (`AdvisoryPanel`, `VideoReplayPanel`, `HistoryPanel`, `AbortController` timeouts/cancellation).
- **Phase 6 & 7:** `ml/export_onnx.py`, `Dockerfile`, `.github/workflows/ci.yml`, `docs/SECURITY_AUDIT.md`, `docs/ROLLBACK.md`, `CHANGELOG.md`, `scripts/package.ps1`.

## Blockers & Pending Manual Steps
- **`BLK-001` (Colab GPU):** Colab MCP is connected (`dae48597e115`), currently on CPU (`CUDA available: False`). Switch **Runtime -> Change runtime type -> T4 GPU** in Colab to run Phase 3 candidate benchmarking (`ml.benchmark_candidates`).
- **`BLK-002` (Drona Hardware P2):** Exact camera protocol, sensor specs, and field footage pending client discovery.
