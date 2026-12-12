# LeafGuard AI

Compact botanical leaf screening and plant disease triage using a shared **MobileNetV3-Small** (`MobileNet_V3_Small_Weights.DEFAULT`) backbone with two lightweight heads:
1. **Binary leaf gate** (`LEAF_DETECTED` / `UNCERTAIN` / `NON_LEAF`)
2. **7-class joint crop/disease head** (`tomato_healthy`, `tomato_early_blight`, `tomato_late_blight`, `tomato_bacterial_spot`, `potato_healthy`, `potato_early_blight`, `potato_late_blight`)

Disease loss is masked strictly to verified supported disease examples; non-leaf negatives and unseen-crop leaves never receive arbitrary disease labels. Inference uses calibrated leaf reject/accept thresholds, temperature scaling, top-2 margin gating, and L2-normalized class prototype cosine distance for OOD rejection.

> **Disclaimer:** Visual screening estimate only, not a laboratory diagnosis. Whole-image classification (single dominant leaf recommended); no bounding boxes or leaf counts are produced.

---

## Prerequisites (First-Time Setup)

Before running LeafGuard AI on a new machine, install:
1. **Python 3.11+** (includes `pip` and `venv`) — https://www.python.org/downloads/ *(on Windows, check "Add Python to PATH")*
2. **Node.js 18+ (LTS)** (includes `npm`, needed once to build the React UI) — https://nodejs.org/
3. **Git** (if cloning from GitHub) — https://git-scm.com/downloads

---

## Option A: One-Command Setup & Launch (Recommended)

If you cloned from GitHub or extracted **`leafguard-ai-with-artifact.zip`** (already includes the trained 4.61 MB model in `artifacts/leafguard_mv3small.pt`):

### Windows (PowerShell)
```powershell
powershell -ExecutionPolicy Bypass -File .\scripts\setup_and_run.ps1
```

### macOS / Linux
```bash
chmod +x ./scripts/setup_and_run.sh
./scripts/setup_and_run.sh
```

If you received **`leafguard-ai-source.zip`** (source-only, without the trained `.pt` file), pass `-Train` / `--train` to automatically download the public datasets, train, calibrate, evaluate, and launch the app:
```powershell
# Windows (downloads datasets + trains + calibrates + evaluates + starts app)
powershell -ExecutionPolicy Bypass -File .\scripts\setup_and_run.ps1 -Train
```
```bash
# macOS / Linux
./scripts/setup_and_run.sh --train
```

Once the server prints `Uvicorn running on http://127.0.0.1:8000`, open **http://127.0.0.1:8000** in your browser.

---

## Option B: Step-by-Step Manual Setup

### 1. Extract or Clone the Project
Open a terminal in the project root folder (`leafdetatction/`).

### 2. Create a Python Virtual Environment & Install Dependencies
```powershell
# Windows (PowerShell)
python -m venv .venv
.\.venv\Scripts\Activate.ps1
pip install -r requirements-runtime.txt
```
*(If you plan to train, evaluate, or run `pytest`, install `pip install -r requirements.txt` instead.)*

```bash
# macOS / Linux
python3 -m venv .venv
source .venv/bin/activate
pip install -r requirements-runtime.txt
```

### 3. Build the Frontend UI
```powershell
cd frontend
npm install
npm run build
cd ..
```
This builds `frontend/dist/`, which the FastAPI backend serves automatically on port `8000`.

### 4. Start the Application
```powershell
python -m uvicorn backend.app.main:app --host 127.0.0.1 --port 8000
```
Open **http://127.0.0.1:8000** in your browser.

*(Optional)* For frontend hot-reload during UI development (starts **both** backend on `8000` and Vite frontend on `5173` in one command):
```powershell
# Windows (PowerShell)
powershell -ExecutionPolicy Bypass -File .\scripts\run_dev.ps1
```
```bash
# macOS / Linux
chmod +x ./scripts/run_dev.sh
./scripts/run_dev.sh
```
Then open **http://localhost:5173**.

---

## Retraining Locally or on Google Colab / Kaggle

You can run the full ML pipeline locally or upload `notebooks/train_colab.ipynb` to **Google Colab** (`Runtime -> Change runtime type -> GPU`) or **Kaggle** (`Settings -> Accelerator -> GPU`):

```powershell
# 1. Selective download, validation, deduplication, leakage audit, and group splitting
python -m ml.prepare_data --max-pv-per-class 200 --max-ood-per-class 50 --max-coco-ordinary 400 --max-coco-hard 200

# 2. Train frozen heads + validation-driven partial fine-tuning
python -m ml.train --head-epochs 8 --finetune-epochs 5 --batch-size 32

# 3. Calibrate leaf thresholds, disease temperature scaling, and OOD prototype distance
python -m ml.calibrate

# 4. Evaluate on untouched controlled, field (PlantDoc), and OOD test splits
python -m ml.evaluate --device cpu

# 5. Run unit and API tests
python -m pytest -v tests/
```

To package clean shareable ZIPs (`leafguard-ai-source.zip` and `leafguard-ai-with-artifact.zip`):
```powershell
powershell -ExecutionPolicy Bypass -File .\scripts\package.ps1
```

---

## Project Structure
- `backend/app/main.py` — FastAPI server (`/health`, `/api/v1/model-info`, `/api/v1/predict`, `/api/v1/evaluation`, static UI serving)
- `frontend/` — React + TypeScript + Vite UI
- `ml/` — `prepare_data.py`, `model.py`, `train.py`, `calibrate.py`, `evaluate.py`
- `configs/` — `labels.json`, `model_config.json`, `thresholds.json`
- `artifacts/` — Compact inference artifact (`leafguard_mv3small.pt`, 4.24 MB)
- `notebooks/train_colab.ipynb` — Portable Colab/Kaggle GPU training notebook
- `reports/` — Cleaning, training, calibration, and evaluation reports
- `scripts/` — `setup_and_run.ps1`, `setup_and_run.sh`, `package.ps1`
- `tests/` — Data cleaning, model, and API test suite

---

## Troubleshooting
- **PowerShell script blocked:** Run with `powershell -ExecutionPolicy Bypass -File .\scripts\setup_and_run.ps1`.
- **Port 8000 already in use:** Pass `-Port 8001` (Windows) or `--port=8001` (Linux/macOS) or `--port 8001` to `uvicorn`.
- **Model unavailable in UI:** Ensure `artifacts/leafguard_mv3small.pt` exists (included in `leafguard-ai-with-artifact.zip`, or generated by running with `-Train`).

---

## Measured Performance & Artifact Summary

- **Model Version:** `leafguard-mv3small-v2.0.0` (38 classes across 14 crops)
- **Training Hardware:** NVIDIA GeForce RTX 2050 (4 GB VRAM, CUDA 12.6)
- **Selected Stage:** `frozen_transfer_learning` (validation composite `0.8755`)
- **Inference Artifact:** `artifacts/leafguard_mv3small.pt` — **4.61 MB** (`4,837,442` bytes, `weights_only=True` state dict + OOD prototypes)
- **Artifact SHA-256:** `db5aa34cd610d7fe1af6e3219450e5d52174bfc52e9c2d041f4536ac424ee1c2`
- **CPU Inference Latency:** `p50 = 12.09 ms`, `p95 = 15.12 ms` (40 warmed runs)

### Untouched Evaluation Results
| Split | Samples | Leaf Acceptance Recall | Strict Neg Rejection | Hard Neg Rejection | Disease Macro-F1 (Selective) | End-to-End Accuracy |
|---|---:|---:|---:|---:|---:|---:|
| `test_controlled` (PlantVillage + COCO + Plain-Bg Objects) | 888 (714 leaves, 174 neg, 57 hard neg) | **99.86%** | **100.0%** | **100.0%** | **93.83%** (94.26% cov) | **88.94%** |
| `test_field` (PlantDoc Official Test) | 222 leaves | **98.65%** | — | — | **52.2%** (45.05% cov) | 28.83% |

---

## Cloning from GitHub (For New Users)

```bash
git clone https://github.com/<your-username>/leafguard-ai.git
cd leafguard-ai
```
Then run **Option A** (`.\scripts\setup_and_run.ps1` on Windows or `./scripts/setup_and_run.sh` on macOS/Linux).

## Pushing to GitHub (Repo Maintainer)

`.gitignore` already excludes `.venv/`, `node_modules/`, `frontend/dist/`, `data/`, `checkpoints/`, `*.zip`, `.env`, and caches so only clean source code, configs, reports, docs, and the compact `4.61 MB` `artifacts/leafguard_mv3small.pt` are committed:

```powershell
git init
git status                  # Verify no data/, .venv/, node_modules/, or *.zip appear
git add .
git commit -m "Initial LeafGuard AI release (38-class MobileNetV3-Small)"
git branch -M main
git remote add origin https://github.com/<your-username>/leafguard-ai.git
git push -u origin main
```
