# LeafGuard AI — Official Drona Aviation Pluto Camera Integration Requirements

**Addendum to:** `PRD_PRODUCTION_PILOT.md`  
**Branch:** `production-upgrade`  
**Upstream Reference Analyzed:**  
- Repository: `https://github.com/DronaAviation/PROJECTS_WITH_PYTHON`  
- Inspected Commit: `5461bb36691d5abf6a5239e990c5cf8ca60d4e33` (2024-12-05, `Update README.md`, no `LICENSE` file in repo)  
- PyPI Package: `plutocam==0.5.0` (`Apache License, Version 2.0`, `requires_python >= 3.7`, `"communicate with a lewei camera module"`)  
- Hardware Specs (`Manual/PlutoCam.pdf` p.4-5): Pluto X & Pluto 1.2 Wi-Fi Camera Module (720p/1080p video, ~18 FPS live transmission, 30m range, Windows/Linux/macOS)

---

## 1. Classroom & Client Delivery Scope
- **Primary Use Case:** Live classroom demonstration to college students showing drone-camera leaf detection, Healthy/Unhealthy triage, and plant disease screening using the Pluto drone.
- **Standalone Python Requirement:** Must run cleanly as a standalone Python application (`leafguard_sdk` + `examples/*_demo.py`) **without** requiring FastAPI, React, Node.js, cloud GPUs, or internet access.
- **Safety Boundary:** Zero flight-control, arm/disarm, navigation, or spraying logic. Predictions never trigger drone actuation.

## 2. Verified Model & Serialization Decisions
- **Active Classifier (`leafguard-effb0-v3.0.0`, `BSD-3-Clause`):** `artifacts/leafguard_effb0.pt` (`17,839,433` bytes, SHA-256 `54ed72f0f599e79d94fed6b8d695c9b146c56620a77159de74ac353439993590`) and ONNX export `artifacts/leafguard_effb0.onnx` (`17,353,196` bytes, CPU `p50 = 23.10 ms`, `2.2x` speedup over PyTorch).
- **Optional Leaf Detector (`BSD-3-Clause`):** `artifacts/leafguard_ssdlite_leaf.pt` (`9,112,261` bytes, `AP@0.5 = 87.95%` on PlantDoc-Object-Detection-Dataset `TEST`).
- **Preserved Baseline:** `artifacts/leafguard_mv3small.pt` (`4,837,442` bytes, SHA-256 `db5aa34cd610d7fe1af6e3219450e5d52174bfc52e9c2d041f4536ac424ee1c2`).
- **`.pkl` Compatibility Policy:** PyTorch `.pt` (`weights_only=True`) and ONNX `.onnx` remain the default safe formats. A lightweight, safe `.pkl` bundle (`leafguard_effb0_state.pkl` containing only pure Python dicts/NumPy arrays/lists — no pickled classes, threads, or file handles) may be exported and tested for client workflows that require a `.pkl` path, with verified numerical parity and explicit untrusted-pickle warnings.

## 3. Official PlutoCam Pipeline Hardening Requirements
Based on `PlutoCam/livestream.py`, `SaveImg.py`, `savevideo.py`, and `Flask-App/app.py`:
1. **Subprocess Pipeline:** `plutocam stream start --out-file -` -> `ffmpeg -i - -vf scale={W}:{H} -f rawvideo -pix_fmt bgr24 -`.
2. **Exact Frame Reads:** Loop until `width * height * 3` bytes are received; reject partial/truncated EOF frames.
3. **Configurable Resolution:** Default `2048x1152` (per upstream) or classroom-friendly `1280x720` / `640x480` via explicit FFmpeg scaling so parser dimensions always match decoder output.
4. **Deadlock & Cleanup Prevention:** Drain `stderr` in daemon threads into bounded ring buffers; terminate + `wait` + `kill` child processes and close pipe handles cleanly on exit.
5. **Latest-Frame / Stale-Frame Handling:** Drop stale buffered frames when inference lags, enforce stream read timeouts, and support bounded reconnect attempts with backoff.
6. **Hardware Verification Honesty:** All local automated tests use simulated `plutocam`/`ffmpeg` subprocess streams or recorded MP4s; physical Pluto drone testing remains marked **`HARDWARE_VERIFICATION_PENDING`** until executed on client hardware.
