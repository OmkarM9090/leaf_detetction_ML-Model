# LeafGuard AI — Release Checklist

- [x] Raw datasets excluded from git and ZIP (`.gitignore` excludes `data/`, `.venv/`, `node_modules/`, `dist/`, caches, `checkpoints/`)
- [x] Single compact inference artifact (`weights_only=True` `.pt` state dict, no optimizer state)
- [x] Data cleaning, deduplication, group splitting, and leakage audit executed (`ml/prepare_data.py`)
- [x] Transfer learning + validation-driven partial fine-tuning executed (`ml/train.py`)
- [x] Calibration executed on separate `cal` + `cal_ood` splits (`ml/calibrate.py`)
- [x] Untouched evaluation executed on `test_controlled`, `test_field`, and `test_ood` (`ml/evaluate.py`)
- [x] Unit, model, and API tests pass (`pytest`)
- [x] Frontend TypeScript + Vite production build passes (`npm run build`)
- [x] No secrets, tokens, or private images committed
- [x] Source-only ZIP (<5 MB) and Source+Artifact ZIP (<25 MB) packaged and measured
