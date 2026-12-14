# LeafGuard AI — Drone Crop Health & Pluto Camera Integration Platform

LeafGuard AI is a standalone agricultural computer-vision inference package, classroom drone-camera demonstration suite, and optional FastAPI/React screening platform for botanical leaf verification, 2-level Healthy/Unhealthy triage, 38-class crop-disease screening, and optional leaf bounding-box localization.

> **Developer Attribution:** Omkar Mahadik (`OmkarM9090/leaf_detetction_ML-Model`)  
> **Official Client Camera Reference:** Drona Aviation `PROJECTS_WITH_PYTHON` (`PlutoCam`, inspected commit `5461bb36691d5abf6a5239e990c5cf8ca60d4e33`) & `plutocam==0.5.0` (Apache-2.0)  
> **Hardware Verification Status:** **`HARDWARE_VERIFICATION_PENDING`** (All subprocess decoding, BGR-to-RGB conversion, timeout/reconnect, and model inference paths are verified in automated tests using simulated streams and recorded videos; physical Pluto X / Pluto 1.2 camera verification awaits live drone hardware.)

---

## 1. Key Capabilities & Classroom Use Case
- **Standalone Python Execution (No Web Server Required):** Run single-image, webcam, recorded MP4, and live Pluto drone camera demos directly from Python (`leafguard_sdk`) without starting FastAPI, React, or Node.js, and without internet access or cloud GPUs.
- **Pluto Camera Compatibility:** Built for Drona Aviation **Pluto X** and **Pluto 1.2** Wi-Fi camera modules (`plutocam stream start --out-file -` piped into `ffmpeg` raw BGR24), with configurable resolution (`1280x720` default for classroom speed or `2048x1152` native), exact byte-frame assembly, stderr draining (prevents pipe deadlocks), stale-frame dropping, and bounded reconnects.
- **2-Level Triage + 38-Class Screening:**
  1. **Leaf Gate:** Rejects non-leaf objects (phones, hands, soil, machinery).
  2. **2-Level Health Triage (`HEALTHY` / `UNHEALTHY` / `UNCERTAIN`):** Flags stressed/diseased leaves even when fine-grained disease classes are ambiguous.
  3. **38 Supported Crop-Condition Classes across 14 Crops:** Apple, Blueberry, Cherry, Corn, Grape, Orange, Peach, Bell Pepper, Potato, Raspberry, Soybean, Squash, Strawberry, Tomato (`configs/labels.json`).
  4. **Out-of-Distribution (OOD) Guard:** Temperature scaling (`T=1.0304`), margin gating (`0.075`), and prototype cosine distance (`max_ood_distance=0.41`) reject unseen crops (e.g., Rice/Paddy) instead of forcing wrong labels.
- **Optional Leaf Localization (`--detect`):** `SSDLite320-MobileNetV3-Large` (`BSD-3-Clause`, `8.69 MB`) provides real pixel bounding boxes (`AP@0.5 = 87.95%`).
- **Safety Boundary:** Zero flight-control, arm/disarm, navigation, or spraying logic. Predictions never trigger drone actuation.

---

## 2. Architecture Overview

```
+-----------------------+     H.264 / stdout     +----------------------------------+
|  Drona Pluto Camera   | ---------------------> |  ffmpeg -vf scale=W:H -pix_fmt   |
|  (plutocam stream)    |                        |  bgr24 -f rawvideo -             |
+-----------------------+                        +----------------------------------+
                                                                  |
                                                   Exact W*H*3 BGR24 frame reads
                                                   (latest-frame deque, stderr drain)
                                                                  v
+-----------------------+     PredictionOutput   +----------------------------------+
|  OpenCV Classroom HUD | <--------------------- |  LeafGuardClient (leafguard_sdk) |
|  (examples/pluto_demo)|                        |  - Optional SSDLite320 boxes     |
|  [Q/ESC]=Quit [C]=Cap |                        |  - EfficientNet-B0 dual-head     |
+-----------------------+                        |  - Calibrated OOD + ICAR/APEDA KB|
                                                 +----------------------------------+
```

---

## 3. Model Artifacts, Formats & Actual Measured Evaluation (`v3.0.0`)

| Artifact | Format | Size | Recommended Role | SHA-256 (Prefix) |
|---|---|---|---|---|
| `artifacts/leafguard_effb0.pt` | PyTorch `weights_only=True` | `17.01 MB` (`17,839,433` B) | **Default Python SDK & Windows runtime** | `54ed72f0f599` |
| `artifacts/leafguard_effb0.onnx` | ONNX (`opset_version=18`) | `16.55 MB` (`17,353,196` B) | **Fastest CPU runtime (`2.2x` speedup)** on Python 3.12 / Linux / Docker | `6f5ec77491a1` |
| `artifacts/leafguard_effb0_state.pkl` | Pure NumPy-dict `.pkl` | `16.93 MB` (`17,748,285` B) | Client `.pkl` compatibility (`allow_trusted_pkl=True`, `0.0` parity diff) | `2931efa6cf69` |
| `artifacts/leafguard_ssdlite_leaf.pt` | PyTorch `weights_only=True` | `8.69 MB` (`9,112,261` B) | Optional 1-class leaf box detector (`--detect`) | `478f02d08c16` |
| `artifacts/leafguard_mv3small.pt` | PyTorch `weights_only=True` | `4.61 MB` (`4,837,442` B) | Preserved v2 rollback baseline | `db5aa34cd610` |

### Verified Evaluation Metrics (`reports/evaluation_report.json`)
- **Controlled Holdout (`test_controlled`, `n=1,208`):** Leaf recall **`100.00%`**, Non-leaf specificity **`98.95%`**, Hard-negative rejection **`100.00%`**, Selective macro F1 **`94.49%`** (cov `94.07%`), Healthy/Unhealthy triage **`99.18%`**.
- **Real-World Field Holdout (`test_field`, `n=220` PlantDoc):** Leaf recall **`99.09%`**, Selective macro F1 **`64.89%`** (vs `52.20%` v2 baseline), Selective acc **`76.04%`**, **2-Level Healthy/Unhealthy triage `93.10%` at `92.27%` coverage**.
- **Unseen-Crop OOD Holdout (`test_ood`, `n=81` AgML Rice `CC-BY-4.0`):** Leaf recall **`91.36%`**, **OOD Rejection Rate `95.06%`** (`4.94%` false acceptance).
- **Leaf Detector (`PlantDoc-Object-Detection-Dataset` `TEST`, `n=236` images / `452` boxes):** **`AP@0.5 = 87.95%`**, Precision@0.35 = `80.22%`, Recall@0.35 = `82.52%`.
- **ONNX CPU Benchmark (Linux x86_64):** `max_abs_diff <= 6.20e-06`, `100%` top-1 match, ONNX CPU `p50 = 23.10 ms` vs PyTorch CPU `50.81 ms` (`2.2x` speedup).

---

## 4. Prerequisites & Installation

### Supported Python Versions
- **Python 3.12 (Recommended):** Supports PyTorch, OpenCV, `plutocam`, `python-docx`, and `onnxruntime`.
- **Python 3.13–3.15:** Supported with PyTorch `.pt` / `.pkl` runtime (note: `onnxruntime` wheels may not be published for Python 3.15 on Windows yet).

### Step 1: Install FFmpeg & Verify PATH
- **Windows:** Download from [BtbN FFmpeg Builds](https://github.com/BtbN/FFmpeg-Builds/releases) or `winget install Gyan.FFmpeg`, then add `ffmpeg\bin` to System `PATH`.
- **Ubuntu/Debian Linux:** `sudo apt-get update && sudo apt-get install -y ffmpeg`
- Verify:
  ```powershell
  ffmpeg -version
  ```

### Step 2: Create Virtual Environment & Install Dependencies
```powershell
python -m venv .venv
.\.venv\Scripts\Activate.ps1
pip install -r requirements-client.txt
pip install plutocam
```
*(For full web UI + dev/test tools, install `pip install -r requirements.txt`.)*

---

## 5. Classroom Demonstration Commands

### Step A: Official Drona Pluto Camera Connection Test
1. Power on your Pluto drone on a **stationary, flat, safe surface** (props disarmed).
2. Connect your laptop Wi-Fi to the Pluto camera's Wi-Fi network.
3. Verify the raw stream with Drona Aviation's official test command:
   ```powershell
   plutocam stream start --out-file - | ffplay -i -fflags nobuffer -flags low_delay -probesize 32 -sync ext -
   ```

### Step B: Run LeafGuard AI Demos
1. **Single Image Demo:**
   ```powershell
   python examples/image_demo.py --image path/to/leaf.jpg --detect
   ```
2. **Local Webcam Demo:**
   ```powershell
   python examples/webcam_demo.py --camera 0 --interval 0.5 --detect
   ```
3. **Recorded Drone/Field Video Demo:**
   ```powershell
   python examples/video_demo.py --video path/to/flight.mp4 --fps 3.0 --show --detect
   ```
4. **Live Pluto Drone Camera Demo (Classroom):**
   ```powershell
   python examples/pluto_demo.py --width 1280 --height 720 --interval 0.5 --detect
   ```
   Controls: **`Q`** or **`ESC`** to exit cleanly, **`C`** to save the current frame + prediction JSON to `captures/`.

---

## 6. Python SDK Quickstart (Offline, No Server Needed)

```python
from leafguard_sdk import LeafGuardClient

client = LeafGuardClient(enable_detector=True)  # Offline CPU inference
result = client.predict_image("leaf.jpg")
print(result.status, result.health_status, result.crop, result.disease, result.disease_score)

# For OpenCV BGR frames (e.g. from PlutoCam or VideoCapture):
# pred = client.predict_bgr_frame(bgr_frame)

# Optional trusted .pkl loading (only for verified LeafGuard state pkl):
# pkl_client = LeafGuardClient(weights_path="artifacts/leafguard_effb0_state.pkl", verify_manifest=False, allow_trusted_pkl=True)
```

---

## 7. Full Web App (Optional) & Automated Tests
- **Optional React + FastAPI Web UI:** `powershell -ExecutionPolicy Bypass -File .\scripts\run_dev.ps1` (`http://localhost:5173`).
- **Run Automated Tests (29 tests):**
  ```powershell
  .\.venv\Scripts\python.exe -m pytest -v tests/
  ```

---

## 8. Documentation & Handover Guides
- [LeafGuard_Pluto_Integration_Guide.docx](file:///d:/leafdetatction/docs/LeafGuard_Pluto_Integration_Guide.docx) — Principal engineering & client integration guide
- [LeafGuard_Student_Lab_Manual.docx](file:///d:/leafdetatction/docs/LeafGuard_Student_Lab_Manual.docx) — Beginner-friendly college student lab manual
- [HARDWARE_ACCEPTANCE_CHECKLIST.md](file:///d:/leafdetatction/docs/HARDWARE_ACCEPTANCE_CHECKLIST.md) — Physical Pluto camera acceptance checklist
- [MODEL_CARD.md](file:///d:/leafdetatction/MODEL_CARD.md) & [DATASET_PROVENANCE.md](file:///d:/leafdetatction/docs/DATASET_PROVENANCE.md) — Licenses, attribution, and limitations

## 9. Limitations & Attribution
- Covers **38 crop-condition classes across 14 crops**; unseen crops/diseases are flagged `UNSUPPORTED` or `UNCERTAIN` rather than forced.
- Visual screening only — not a laboratory agronomic diagnosis. Do not apply chemical treatments without local agricultural expert (KVK) confirmation.
- **Licenses & Attribution:** Classifier/detector backbones (`torchvision` BSD-3-Clause); PlantVillage (`CC0`), PlantDoc & PlantDoc-Object-Detection (`CC-BY-4.0`), AgML Rice (`CC-BY-4.0`), `plutocam` (`Apache-2.0`), Drona Aviation `PROJECTS_WITH_PYTHON` (attributed).
