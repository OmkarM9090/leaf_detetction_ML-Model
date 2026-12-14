# LeafGuard Pluto — Final Independent QA & Client Acceptance Report

**Audit Date:** 2026-12-14  
**Branch:** `production-upgrade`  
**Host Environment:** HP Victus, Windows, 8 GB RAM, Python 3.15.0 (`.venv`), CPU inference  
**Budget:** INR 0 additional expenditure

---

## 1. Release State Separation (Strict Verification Gates)

| Release Gate | Status | Summary |
|---|---|---|
| **Software Verified** | **PASS** | `29/29` automated tests passed (`23.89s`), `frontend` `tsc -b && vite build` passed (`2.62s`), standalone SDK & CLI demos verified. |
| **Model Performance Verified** | **PASS (with documented limits)** | `leafguard-effb0-v3.0.0` (`64.89%` field sel F1, `93.10%` health triage acc at `92.27%` cov, `95.06%` Rice OOD rejection) & `SSDLite320` (`87.95%` AP@0.5) verified on Colab T4; realistic & edge-case inputs tested locally. |
| **Windows Deployment Verified** | **PARTIAL PASS** | PyTorch `.pt` (`28.32 ms` p50) & `.pkl` (`0.0` diff) verified in clean extracted ZIP on Windows Python 3.15.0. **Windows ONNXRuntime** & **live `ffmpeg` binary** are `NOT_TESTED` on this host (`onnxruntime` has no Python 3.15 wheel; `ffmpeg` is not installed on PATH). |
| **Physical Hardware Verified** | **BLOCKED (`HARDWARE_VERIFICATION_PENDING`)** | No physical Drona Aviation Pluto X / 1.2 drone attached; subprocess pipeline verified with simulated streams only. |
| **Client Acceptance** | **PENDING** | Awaiting client execution of `docs/HARDWARE_ACCEPTANCE_CHECKLIST.md` on stationary Pluto drone. |

---

## 2. Detailed QA Test Matrix

| ID | Test Case | Expected Result | Actual Result | Status | Evidence / Risk / Corrective Action |
|---|---|---|---|---|---|
| QA-01 | Artifact SHA-256 & manifest check | Exact SHA-256 match for `leafguard_effb0.pt`, `.onnx`, `_state.pkl`, `ssdlite_leaf.pt`; fail-closed on mismatch | Exact match (`54ed72f0f599...`); `configs/model_config.json` `feature_dim` fixed (`576 -> 1280`) | **PASS** | `artifacts/manifest.json`, `tests/test_regression_security.py` |
| QA-02 | Classifier v3 vs v2 evaluation | v3 beats v2 on real-world field & OOD metrics without test leakage | Field sel F1 `64.89%` vs `52.20%`; Health triage `93.10%` (`cov 92.27%`); Rice OOD rejection `95.06%` | **PASS** | `reports/evaluation_report.json`, `reports/evaluation_report.md` |
| QA-03 | SSDLite320 detector verification | Fine-tuned 1-class leaf detector (`CC-BY-4.0` PlantDoc boxes), real mAP, optional `--detect` flag | `AP@0.5 = 87.95%`, `P@0.35 = 80.22%`, `R@0.35 = 82.52%` (`236` imgs / `452` boxes) | **PASS** | `reports/detector_report.json`; no fake boxes generated when disabled |
| QA-04 | Complete automated test suite | All unit, API, security, SDK, and PlutoCam tests pass | `29 passed in 23.89s` | **PASS** | `pytest -v tests/` (`tests/test_pluto_integration.py` + 4 suites) |
| QA-05 | PKL & ONNX serialization parity | Pure-array `.pkl` matches `.pt`; ONNX matches `.pt` | `.pkl` `0.0` max abs diff on Windows; ONNX `6.20e-06` diff & `2.2x` speedup on Colab Linux | **PASS (ONNX Linux)** / **NOT_TESTED (ONNX Win)** | `reports/pkl_parity_report.json`, `reports/onnx_benchmark_report.json`; use Python 3.12 on Windows for ONNXRuntime |
| QA-06 | Realistic & edge-case image matrix | Correct leaf/health/disease on real photos; safe abstention/warnings on edge cases | Real phone=`NON_LEAF`; Healthy tomato=`SUPPORTED tomato_healthy (0.7594)`; Early blight=`SUPPORTED tomato_early_blight (0.6016)`; Blur/Dark/Low-res flagged warnings; **Limitation:** solid green square gave `leaf=0.8349` (`UNSUPPORTED` disease) | **PASS (with logged limit)** | `scratch/qa_benchmark_and_inputs.py`; OOD gate still blocked false disease diagnosis on green square |
| QA-07 | PlutoCam fault-injection tests | Handles partial chunks, EOF, missing `plutocam`/`ffmpeg`, timeout, bounded reconnects, clean exit | All 7 Pluto integration tests passed; `shell=False`, `stderr` drained, zero leaked procs | **PASS (Simulated)** | `leafguard_sdk/pluto_camera.py`, `tests/test_pluto_integration.py` |
| QA-08 | Windows CPU performance & RAM | Fits 8 GB RAM with single model load and stable memory | Load `274.9 ms` (cls) / `578.3 ms` (det+cls); warmed p50 `28.32 ms` (cls, `35.3 FPS`) / `56.92 ms` (det+cls, `16.0 FPS`); Peak RSS `705.6 MB` | **PASS** | `scratch/qa_benchmark_and_inputs.py`; 30-min sustained live drone test `NOT_TESTED` without hardware |
| QA-09 | Clean offline client ZIP extraction | Standalone Python execution without `backend/` or `frontend/` | Extracted `leafguard-pluto-client-delivery.zip` to clean folder; `image_demo.py --detect` succeeded offline | **PASS** | `scripts/package_client_zip.ps1` |
| QA-10 | Security & dependency audit | Fail-closed `.pkl`, `weights_only=True` `.pt`, SSRF guard, upload limits, no secrets | Verified in code & `tests/test_regression_security.py`; `pip-audit` not installed & `npm audit` offline-blocked in sandbox | **PARTIAL PASS** | `docs/SECURITY_AUDIT.md`; run `pip-audit`/`npm audit` in CI |
| QA-11 | Physical Pluto drone camera test | Live Wi-Fi video -> OpenCV HUD predictions on stationary drone | Physical drone hardware not present | **BLOCKED (`HARDWARE_VERIFICATION_PENDING`)** | Execute `docs/HARDWARE_ACCEPTANCE_CHECKLIST.md` on client hardware |

---

## 3. Concise Client Release Checklist
1. Extract `leafguard-pluto-client-delivery.zip` on target Windows/Linux laptop.
2. Install **Python 3.12** (recommended for ONNXRuntime) or **Python 3.13–3.15** (PyTorch `.pt`/`.pkl`) and **FFmpeg** on `PATH`.
3. Create venv, run `pip install -r requirements-client.txt` and `pip install plutocam`.
4. Test offline sample: `python examples/image_demo.py --image examples/sample_inputs/sample_leaf_synthetic.png --detect`.
5. Complete `docs/HARDWARE_ACCEPTANCE_CHECKLIST.md` on a stationary, disarmed Pluto X / Pluto 1.2 drone before any classroom flight demonstration.
