# LeafGuard AI — Project Status

**Last Updated:** 2026-12-12  
**Status:** Complete (all P0 requirements implemented, trained, calibrated, evaluated, tested, and packaged)

## Hardware & Environment
- **GPU (Training):** NVIDIA GeForce RTX 2050 (4096 MiB VRAM, CUDA 12.6, PyTorch 2.14.1+cu126)
- **CPU (Serving & Eval):** Default portable CPU inference (`p50 = 12.09 ms`, `p95 = 15.12 ms`)
- **Python:** 3.15.0 (`.venv`)
- **Node:** v24.21.0 / npm 11.19.0

## Completed Milestones
- [x] **Data Preparation (`ml/prepare_data.py`):** 11,567 candidates processed -> **11,457 clean samples** across all 38 PlantVillage classes (14 crops), full PlantDoc field images, and COCO ordinary/hard/plain-background object negatives; 110 quarantined. Splits: `train` (8,109), `val` (1,344), `cal` (892), `test_controlled` (888), `test_field` (222 PlantDoc).
- [x] **Training (`ml/train.py`):** 8 epochs frozen-backbone transfer learning (`val leaf_f1=0.9979`, `val disease_macro_f1=0.7531`, composite `0.8755`) vs 8 epochs partial fine-tuning (`0.8715`); validation selected `frozen_transfer_learning`.
- [x] **Calibration (`ml/calibrate.py`):** Calibrated on `cal` (`reject_threshold=0.25`, `accept_threshold=0.904`, `temperature=0.8247`, `min_confidence=0.5229`, `min_margin=0.1896`, `max_ood_distance=0.3`).
- [x] **Untouched Evaluation (`ml/evaluate.py`):**
  - `test_controlled` (888): Leaf recall **99.86%**, Strict negative rejection **100.0%**, Hard negative rejection **100.0%**, 38-class Disease macro-F1 **93.83%** (coverage 94.26%, e2e acc 88.94%).
  - `test_field` (222 PlantDoc): Leaf recall **98.65%**, Disease macro-F1 **52.2%** (coverage 45.05%, e2e acc 28.83%).
- [x] **Backend & Frontend (`backend/app/main.py`, `frontend/`):** FastAPI singleton serving + React/TypeScript/Vite UI (`npm run build` passed, inline SVG favicon added to fix `/favicon.ico` 404).
- [x] **Tests (`pytest`):** 12/12 passed in 10.85s (`test_data_cleaning.py`, `test_model.py`, `test_api.py`).
- [x] **Packaging (`scripts/package.ps1`):** `leafguard-ai-source.zip` (**0.085 MB**), `leafguard-ai-with-artifact.zip` (**3.971 MB**), `artifacts/leafguard_mv3small.pt` (**4.239 MB**).

## Known Limitations & Blockers
1. **PlantDoc `train/` extraction MAX_PATH on Windows:** One long filename in `PlantDoc-Dataset/train/Blueberry leaf/` hit Windows' 260-char path limit before `Tomato`/`Potato` training folders were extracted. As a result, training used PlantVillage studio images only, causing the OOD prototype gate (`max_ood_distance=0.1863`) to conservatively withhold diagnosis on most cluttered `test_field` leaves.
2. **Python 3.15 + `safetensors` / `TestClient` thread issue:** `safetensors` 0.8.0 C-extension segfaulted on Python 3.15; switched to PyTorch's native `torch.load(..., weights_only=True)` `.pt` state_dict and synchronous main-thread inference in FastAPI `async def predict`.

## Startup Command
```powershell
d:\leafdetatction\.venv\Scripts\python.exe -m uvicorn backend.app.main:app --host 127.0.0.1 --port 8000
```
Open `http://127.0.0.1:8000`.
