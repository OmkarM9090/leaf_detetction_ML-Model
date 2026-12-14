# LeafGuard AI — Production Pilot Status

**Last Updated:** 2026-12-14 (v3.0.0 Promoted & Verified — Hardware Integration `BLK-002` Pending Client Specs)  
**Branch:** `production-upgrade`  
**Active Promoted Artifact:** `artifacts/leafguard_effb0.pt` (`17,839,433` bytes, SHA-256 `54ed72f0f599e79d94fed6b8d695c9b146c56620a77159de74ac353439993590`) + `artifacts/leafguard_ssdlite_leaf.pt` (`9,112,261` bytes)  
**Preserved Rollback Baseline:** `artifacts/leafguard_mv3small.pt` (`4,837,442` bytes, SHA-256 `db5aa34cd610d7fe1af6e3219450e5d52174bfc52e9c2d041f4536ac424ee1c2`)

## Summary of Verified Progress
- **Local Engineering & Integration:** Complete on `production-upgrade` (`22/22` pytest passed in `11.72s` against promoted `v3.0.0` models, multi-backbone `LeafGuardModel`, 2-level `HEALTHY`/`UNHEALTHY`/`UNCERTAIN` triage, `ml/detector.py` `SSDLite320` localization, `leafguard_sdk`, `FrameSource` MP4/webcam replay + Drona adapter contract, ICAR/APEDA KB, React UI `npm run build` `2.71s`, `Dockerfile`, CI, release ZIPs packaged).
- **Task 1 (`BLK-001` Colab T4 GPU):** **RESOLVED & COMPLETED** — Promoted `leafguard_effb0.pt`, `leafguard_effb0.onnx`, and `leafguard_ssdlite_leaf.pt` into `artifacts/` with updated `manifest.json`, `configs/model_config.json`, `configs/thresholds.json`, and `reports/`.
- **Task 3 (Colab T4 Winning Classifier `leafguard-effb0-v3.0.0`, `17.01 MB` PT / `16.55 MB` ONNX, `BSD-3-Clause`):**
  - Dataset: `15%` `plantdoc_train` in `cal` (`1,563` cal total) + `162` unseen-crop Rice OOD samples (`Project-AgML/rice_leaf_disease_classification_2`, `CC-BY-4.0`: `81` `cal_ood`, `81` `test_ood`).
  - `test_controlled (n=1,208)`: `leaf_rec = 100.00%`, `nonleaf_spec = 98.95%`, `hard_neg_rej = 100.00%`, `sel_macro_f1 = 94.49%`, `sel_acc = 94.65%`, `cov = 94.07%`, `ece = 0.0406`, `health_acc = 99.18%` (`cov = 98.29%`).
  - `test_field (n=220)`: `leaf_rec = 99.09%`, `raw_acc = 55.00%`, `sel_macro_f1 = 64.89%` (vs `52.20%` baseline), `sel_acc = 76.04%`, `e2e_acc = 33.18%`, **`health_acc = 93.10%` (`cov = 92.27%`)**.
  - `test_ood (n=81 Rice)`: `leaf_rec = 91.36%`, **`ood_rejected = 95.06%`** (`false_accept = 4.94%`).
- **Task 4 (Leaf Localization `leafguard_ssdlite_leaf.pt`, `8.69 MB`, `BSD-3-Clause`):**
  - Trained on `PlantDoc-Object-Detection-Dataset` (`CC-BY-4.0`, `2,342` train imgs / `8,469` boxes). Untouched `TEST (236` imgs / `452` boxes): **`AP@0.5 = 87.95%`**, `P@0.35 = 80.22%`, `R@0.35 = 82.52%`.
- **Task 5 (ONNX Parity on Colab):** `max_abs_diff <= 6.20e-06`, `100%` top-1 match, ONNX CPU `p50 = 23.10 ms` (`2.2x` vs PyTorch `50.81 ms`).

## Open Client Blocker
- `BLK-002`: Physical Drona Aviation drone hardware/protocol integration & field flight validation (P2 — awaiting client hardware specs; hardware-independent `DronaCameraAdapter` contract & MP4 replay ready).
