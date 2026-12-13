# LeafGuard AI — Production Upgrade Plan

## Strategy
Upgrade the existing 38-class baseline incrementally on the `production-upgrade` branch without breaking backward compatibility or overwriting `artifacts/leafguard_mv3small.pt` until a replacement proves measurable field improvement on identical overlapping splits.

## Execution Phases

- **Phase 0 (Completed):** Repo/hardware/Colab MCP verification, `production-upgrade` branch, 12/12 baseline tests, persistent memory docs.
- **Phase 1 (Current):**
  - `P1-01`: Complete `PRODUCTION_AUDIT.md`, `PRODUCTION_PLAN.md`, `ARCHITECTURE.md`.
  - `P1-02`: Fix critical reliability & security defects:
    - Generate & verify `artifacts/manifest.json` (SHA-256, version, class count, preprocessing, fail-closed).
    - Harden `backend/app/main.py` (`Content-Length` pre-check, `finally: await image.close()`, animated/tiny `<16px` rejection, `/health/live` & `/health/ready`, `X-Request-ID`, sanitized errors, structured logging).
    - Fix Union-Find connected-component duplicate grouping in `ml/prepare_data.py`.
    - Add bounded `--preload-max-mb` and full resume checkpointing (`epoch`, `optimizer`, `scheduler`, `scaler`, `rng`) in `ml/train.py`.
    - Add real-artifact regression tests (`tests/test_regression_security.py`).
- **Phase 2:** Dataset provenance/licensing report (`docs/DATASET_PROVENANCE.md`), diverse OOD calibration/test curation, reusable cloud CLI/Colab workflow.
- **Phase 3:** Remote Colab GPU benchmarking (MobileNetV3-Small vs MobileNetV3-Large vs EfficientNet-B0 vs disease-trained DINOv2 if license/weights permit) — gated on Colab T4 GPU (`BLK-001`).
- **Phase 4:** `leafguard_sdk` reusable Python package + `FrameSource` (image, recorded MP4, webcam, Drona adapter contract) + bounded queue/timestamps/quality gate.
- **Phase 5:** Deterministic source-linked agricultural knowledge engine + modular frontend upgrade (video replay, webcam, advisory, history, export).
- **Phase 6:** ONNX export + parity benchmark, Ruff/mypy/ESLint/security checks, Dockerfile, GitHub Actions CI, lightweight packaging.
- **Phase 7:** Final regression testing, rollback guide, client discovery checklist, handover docs.
