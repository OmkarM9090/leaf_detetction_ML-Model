# LeafGuard AI — Production Pilot Status

**Last Updated:** 2026-12-14 (Session Pause Checkpoint)  
**Branch:** `production-upgrade`  
**Preserved Baseline Artifact:** `artifacts/leafguard_mv3small.pt` (`4,837,442` bytes, SHA-256 `db5aa34cd610d7fe1af6e3219450e5d52174bfc52e9c2d041f4536ac424ee1c2`)

## Summary of Verified Progress
- **Phases 0, 1, 2, 4, 5, 6, 7 (Local Engineering & Verification):** Complete on `production-upgrade` (`21/21` pytest passed in `14.68s` on Python 3.15, multi-backbone `mobilenet_v3_small`/`mobilenet_v3_large`/`efficientnet_b0` + 2-level `HEALTHY`/`UNHEALTHY`/`UNCERTAIN` leaf health triage across `ml/model.py`, `backend`, `leafguard_sdk`, and React UI; frontend `tsc -b && vite build` passed in `2.71s`, release ZIPs packaged).
- **Task 1 (`BLK-001` Colab T4 GPU):** **RESOLVED** — Connected to Google Colab Tesla T4 GPU (`3d45dab84ee5`, `14.56 GiB` VRAM, PyTorch `2.14.1+cu130`, TensorFlow `2.21.0`, `12.67 GiB` RAM, `112.54 GiB` free disk).
- **Task 2 & 3 (Colab T4 Dataset Prep & Candidate Benchmarking — In Progress, Phase 3 kept `BLOCKED` until final OOD curation, field calibration, training & artifact selection complete):**
  - Executed `ml.prepare_data` on Colab (`14,724` clean samples: `train=10,393`, `val=1,686`, `cal=1,215`, `test_controlled=1,208`, `test_field=220`, `cal_ood=1`, `test_ood=1`). Confirmed `cal` has 0 `plantdoc_train` samples and `cal_ood`/`test_ood` have only 1 sample each.
  - `Baseline MV3-Small` (`4.61 MB`): `test_controlled` `sel_macro_f1 = 94.02%`, `test_field` (`n=221`) `sel_macro_f1 = 52.20%`, `cov = 45.25%`, `e2e_acc = 28.96%`.
  - `KumarjitC/plantulus-doctor` (`plantulus_doctor_fp16.tflite`, `MIT`, `11.9 MB`, 31/38 overlap): `test_controlled` (`n=904`) `acc = 99.89%`, `macro_f1 = 99.89%`, `cpu_p50 = 23.81 ms`; `test_field` (`n=188`) **`acc = 37.77%`, `macro_f1 = 38.42%`**, `cpu_p50 = 25.37 ms`.
  - `rodynaemad/plant-disease-dinov2-small` (`88.4 MB`, `CC-BY-SA-4.0`): `test_controlled` `macro_f1 = 99.39%`, `test_field` **`macro_f1 = 30.06%`**, `e2e_acc = 38.91%` (overfits PlantVillage studio backgrounds; `54.96 ms` GPU).
  - `mobilenet_v3_small` (field-balanced `3.5x` PlantDoc + FT, `4.54 MB`): `test_controlled` `sel_macro_f1 = 89.70%`, `test_field` **`sel_macro_f1 = 58.52%`**, `cov = 57.47%`, `e2e_acc = 37.56%`.
  - `mobilenet_v3_large` (field-balanced + FT, `13.10 MB`): `test_controlled` `sel_macro_f1 = 94.21%`, `test_field` `leaf_recall = 99.55%`, `sel_macro_f1 = 56.83%`, `cov = 28.96%` (overly strict studio-calibrated `marg=0.2786`).
  - `efficientnet_b0` (field-balanced + FT, `17.65 MB`): `val_comp = 0.8891` (best), `test_controlled` `sel_macro_f1 = 94.85%`, `test_field` **`sel_macro_f1 = 72.21%`**, `sel_acc = 80.0%`, `cov = 40.72%`, `e2e_acc = 32.58%` (also affected by studio-calibrated `marg=0.2912`).
- **Task 4 (Drone Localization Audit):** Verified `PlantDoc-Dataset-master.zip` has classification crops only (no bounding boxes); `localization_supported = false` (no fake boxes).
- **Task 5 (ONNX Parity on Colab Linux x86_64):** Verified `ONNX 1.23.2` + `ONNXRuntime 1.32.0` against baseline `leafguard_mv3small.pt` (`max_abs_diff <= 6.44e-06`, `100%` top-1 match, ONNX CPU `p50 = 3.90 ms` vs PyTorch `13.40 ms` — **3.44x speedup**).

## Pending / Next Session
- Finish Phase 3 on Colab T4: build diverse `cal_ood`/`test_ood` unseen-crop sets (100+ samples) and include field samples in `cal`, train & field-calibrate `efficientnet_b0` / `mobilenet_v3_large` (saving persistent checkpoints), evaluate full metrics, export winning model to single-file ONNX + verify parity, and run full Task 6/7 integration & regression.
- `BLK-002`: Drona Aviation hardware/protocol discovery (P2).
