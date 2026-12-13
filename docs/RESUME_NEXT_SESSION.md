# LeafGuard AI — Resume Next Session Guide

**Current Branch:** `production-upgrade`  
**Last Verified Commit:** `f7975b4` (plus end-of-session checkpoint commit)  
**Preserved Baseline:** `artifacts/leafguard_mv3small.pt` (`4.613 MB`, `db5aa34cd610d7fe1af6e3219450e5d52174bfc52e9c2d041f4536ac424ee1c2`)

---

## 1. Completed Work (Do Not Repeat)
- **Phases 0, 1, 2, 4, 5:** Repo audit, `artifacts/manifest.json` fail-closed SHA-256 verification, FastAPI security/reliability hardening, Union-Find duplicate clustering, `leafguard_sdk` + `FrameSource` MP4/webcam replay + Drona adapter contract, ICAR/APEDA `KnowledgeEngine`, modular React UI (`AdvisoryPanel`, `VideoReplayPanel`, `HistoryPanel`), `Dockerfile`, `.github/workflows/ci.yml`, `19/19` pytest passing.
- **Task 1 (`BLK-001`):** Confirmed Google Colab T4 GPU (`14.56 GB` VRAM) works via `colab-mcp`.
- **Task 2 (Initial Benchmark Evidence on `test_field` n=221):**
  - `Baseline MV3-Small`: `52.20%` sel macro F1, `45.25%` cov, `28.96%` e2e acc
  - `dinov2-small` (`CC-BY-SA-4.0`): `30.06%` macro F1, `38.91%` e2e acc
  - `mv3_small` (field-boosted + FT): `58.52%` sel macro F1, `57.47%` cov, `37.56%` e2e acc
  - `mv3_large` (field-boosted + FT): `56.83%` sel macro F1, `28.96%` cov, `99.55%` leaf recall
  - `efficientnet_b0` (field-boosted + FT): **`72.21%` sel macro F1**, `80.0%` sel acc, `40.72%` cov, `32.58%` e2e acc
- **Task 4:** Confirmed `PlantDoc-Dataset-master.zip` has no bounding boxes (`localization_supported: false`).
- **Task 5 (Baseline ONNX Parity):** Verified on Colab Linux (`max_abs_diff <= 6.44e-06`, ONNX `p50 = 3.90 ms` vs PyTorch `13.40 ms`).

---

## 2. Exact Next Tasks (Execute Sequentially)

### Step 1: Reconnect Colab T4 GPU & Persist Checkpoints
1. Open Google Colab (`Runtime -> Change runtime type -> T4 GPU -> Save`) and reconnect `colab-mcp` (`open_colab_browser_connection`).
2. Mount Google Drive (if user approves) or save outputs under `/content/drive/MyDrive/leafguard_checkpoints/` so checkpoints survive disconnects.

### Step 2: Complete Task 2 & Task 3 (Field Calibration + OOD + `plantulus-doctor`)
1. Benchmark `KumarjitC/plantulus-doctor` (`MIT`, `plantulus_doctor_fp16.tflite`) on `test_field` overlapping classes.
2. Build a diverse **100+ sample OOD unseen-crop set** (e.g., Paddy Doctor / Rice leaves + COCO hard negatives) for `cal_ood` and `test_ood` (replacing the 1-sample OOD gap).
3. Fix studio-biased disease margin calibration (calibrate `min_confidence` and `min_margin` using field/diverse calibration samples so `efficientnet_b0` / `mobilenet_v3_large` field coverage rises without sacrificing precision).
4. Evaluate winning candidate on untouched `test_controlled`, `test_field`, and `test_ood` (full confusion matrices, per-class metrics, ECE/Brier). Promote into `artifacts/` ONLY if it beats the `4.61 MB` baseline on field metrics.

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
