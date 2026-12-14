# LeafGuard AI — Troubleshooting Guide

1. **`'ffmpeg' is not recognized` / `FileNotFoundError: 'ffmpeg' executable not found on PATH`**
   - Install FFmpeg (e.g., `winget install Gyan.FFmpeg` on Windows or `sudo apt install ffmpeg` on Linux) and add the `bin/` folder to System `PATH`. Verify with `ffmpeg -version`.
2. **`'plutocam' executable not found on PATH`**
   - Activate your virtual environment and run `pip install plutocam`. Verify with `plutocam --help`.
3. **`Pluto camera stream interrupted (timeout_after_6.0s)`**
   - Ensure the laptop is connected to the Pluto drone's Wi-Fi network, drone battery is `>= 3.4V`, and `plutocam stream start --out-file - | ffplay -i -fflags nobuffer -flags low_delay -probesize 32 -sync ext -` shows video first.
4. **Slow inference or laggy video window**
   - Use `--interval 0.5` or `--interval 1.0` so the HUD renders smoothly at camera FPS while running ML inference periodically, and use `--width 1280 --height 720` instead of `2048x1152`.
5. **`Refusing to load .pkl without allow_trusted_pkl=True`**
   - Pickle files can execute arbitrary code if tampered with. LeafGuard defaults to safe `weights_only=True` `.pt` or `.onnx`. Only pass `allow_trusted_pkl=True` for verified `leafguard_effb0_state.pkl` files.
6. **`Artifact SHA-256 mismatch`**
   - Re-verify `artifacts/manifest.json` against `artifacts/leafguard_effb0.pt` or restore from `docs/ROLLBACK.md`.
