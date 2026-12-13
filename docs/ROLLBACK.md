# LeafGuard AI — Model & Release Rollback Guide

## 1. Rollback Model Artifact Only
The baseline 38-class model is preserved in Git on `main` (`e38bb90`) and as `artifacts/leafguard_mv3small.pt` (SHA-256 `db5aa34cd610d7fe1af6e3219450e5d52174bfc52e9c2d041f4536ac424ee1c2`).
To roll back to a previous validated artifact:
1. Restore the previous `.pt` file into `artifacts/leafguard_mv3small.pt` and its matching `configs/labels.json`, `configs/model_config.json`, `configs/thresholds.json`, and `artifacts/manifest.json`.
2. Verify manifest SHA-256 matches before restarting:
   ```powershell
   python -c "from ml.model import load_inference_bundle; b = load_inference_bundle(); print('Verified:', b.artifact_sha256)"
   ```
3. Restart the server (`uvicorn backend.app.main:app --host 127.0.0.1 --port 8000`).

## 2. Rollback Codebase Branch
To revert to the pre-pilot `main` branch:
```powershell
git checkout main
```
