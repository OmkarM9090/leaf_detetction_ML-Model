# LeafGuard AI — Resume Next Session Guide

**Current Branch:** `production-upgrade`  
**Last Verified Commit:** `be797fa` (plus session pause checkpoint commit)  
**Preserved Baseline:** `artifacts/leafguard_mv3small.pt` (`4.613 MB`, `db5aa34cd610d7fe1af6e3219450e5d52174bfc52e9c2d041f4536ac424ee1c2`)

---

## 1. Completed Work (Do Not Repeat)
- **Phases 0, 1, 2, 4, 5:** Repo audit, `artifacts/manifest.json` fail-closed SHA-256 verification, FastAPI security/reliability hardening, Union-Find duplicate clustering, `leafguard_sdk` + `FrameSource` MP4/webcam replay + Drona adapter contract, ICAR/APEDA `KnowledgeEngine`, modular React UI (`AdvisoryPanel`, `VideoReplayPanel`, `HistoryPanel`), `Dockerfile`, `.github/workflows/ci.yml`, `19/19` pytest passing (`22.14s` on Python 3.15).
- **Task 1 (`BLK-001`):** Confirmed Google Colab T4 GPU (`3d45dab84ee5`, `14.56 GiB` VRAM, PyTorch `2.14.1+cu130`, TensorFlow `2.21.0`) works via `colab-mcp`.
- **Task 2 (Benchmark Evidence on `test_field` & `test_controlled`):**
  - `Baseline MV3-Small`: `test_field` (`n=221`) `52.20%` sel macro F1, `45.25%` cov, `28.96%` e2e acc
  - `KumarjitC/plantulus-doctor` (`MIT`, `11.9 MB` FP16 TFLite, 31/38 overlap): `test_controlled` (`n=904`) `99.89%` acc / `99.89%` macro F1; `test_field` (`n=188`) **`37.77%` acc / `38.42%` macro F1**, `cpu_p50 = 25.37 ms`
  - `dinov2-small` (`CC-BY-SA-4.0`): `30.06%` macro F1, `38.91%` e2e acc
  - `mv3_small` (field-boosted + FT): `58.52%` sel macro F1, `57.47%` cov, `37.56%` e2e acc
  - `mv3_large` (field-boosted + FT): `56.83%` sel macro F1, `28.96%` cov, `99.55%` leaf recall
  - `efficientnet_b0` (field-balanced + FT): **`72.21%` sel macro F1**, `80.0%` sel acc, `40.72%` cov, `32.58%` e2e acc
- **Task 4:** Confirmed `PlantDoc-Dataset-master.zip` has no bounding boxes (`localization_supported: false`).
- **Task 5 (Baseline ONNX Parity):** Verified on Colab Linux (`max_abs_diff <= 6.44e-06`, ONNX `p50 = 3.90 ms` vs PyTorch `13.40 ms`).

---

## 2. Exact Next Tasks (Execute Sequentially)

### Step 1: Reconnect Colab T4 GPU & Prepare OOD + Field Calibration Splits
1. Open Google Colab (`T4 GPU`) and reconnect `colab-mcp` (`open_colab_browser_connection`).
2. Run `ml.prepare_data` (if fresh Colab runtime) and **curate a 100+ sample diverse OOD unseen-crop set** (e.g., public Rice/Paddy or unmapped PlantDoc/hard negatives) for `cal_ood` and `test_ood` (fixing the 1-sample OOD gap).
3. Include field (`plantdoc_train`) samples in `cal` so disease margin calibration is not 100% studio-biased.

### Step 2: Complete Task 3 (Field-Calibrated Training & Artifact Selection)
1. Train/fine-tune `efficientnet_b0` and `mobilenet_v3_large` on Colab T4 with field-aware margin/temperature/OOD calibration (not tuned on final test).
2. Evaluate winning candidate on untouched `test_controlled`, `test_field`, and `test_ood` (full confusion matrices, per-class metrics, ECE/Brier). Promote into `artifacts/` ONLY if it beats the `4.61 MB` baseline on field metrics.

### Step 3: Task 4 (Drone Localization Investigation)
- Check `pratikkayal/PlantDoc-Object-Detection-Dataset` availability and commercial license compatibility (avoid AGPL-3.0 Ultralytics unless licensed; evaluate `torchvision` SSDLite320-MobileNetV3-Large or Apache-2.0 detector). Train/eval mAP on Colab T4 only if clean box-labelled data & rights are confirmed.

### Step 4: Task 5, 6, 7 (Final ONNX Export, Full Integration & Release)
1. Export final selected model to single-file ONNX (`python -m ml.export_onnx`) in Colab or Docker (`python:3.12-slim`), verify numerical parity and CPU latency.
2. Update `artifacts/manifest.json`, `configs/model_config.json`, `configs/thresholds.json`, `reports/evaluation_report.*`, `MODEL_CARD.md`, and `README.md`.
3. Run full local verification:
   ```powershell
   d:\leafdetatction\.venv\Scripts\python.exe -m pytest -v tests/
   cd d:\leafdetatction\frontend; npm run build
   cd d:\leafdetatction; powershell -ExecutionPolicy Bypass -File .\scripts\package.ps1
   ```
4. Commit locally on `production-upgrade` (do not push to GitHub without explicit approval).
