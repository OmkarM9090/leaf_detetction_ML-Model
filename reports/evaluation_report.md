# LeafGuard AI — Independent Evaluation Report (`v3.0.0` vs `v2.0.0` Baseline)

- **Active Model Version:** `leafguard-effb0-v3.0.0` (`efficientnet_b0`, `BSD-3-Clause`)
- **PyTorch Artifact:** `artifacts/leafguard_effb0.pt` (`17.013 MB` / `17,839,433` bytes, SHA-256 `54ed72f0f599e79d94fed6b8d695c9b146c56620a77159de74ac353439993590`)
- **ONNX Artifact:** `artifacts/leafguard_effb0.onnx` (`16.549 MB` / `17,353,196` bytes, Colab Linux CPU `p50=23.10 ms`, `p95=27.16 ms`)
- **Safe PKL Artifact:** `artifacts/leafguard_effb0_state.pkl` (`16.926 MB` / `17,748,285` bytes, `0.0` max abs diff vs `.pt`)
- **Optional Detector:** `SSDLite320-MobileNetV3-Large` (`artifacts/leafguard_ssdlite_leaf.pt`, `8.69 MB`, `AP@0.5 = 87.95%`, `P@0.35 = 80.22%`, `R@0.35 = 82.52%` on `PlantDoc-Object-Detection-Dataset` `TEST`, `n=236` / `452` boxes)

## Controlled Holdout (`test_controlled`, `n=1,208`: 1,113 leaves, 95 non-leaves)
- **Leaf Acceptance Recall:** `1.0000` (100.00%)
- **Non-Leaf Specificity:** `0.9895` (98.95%) | **Hard-Negative Rejection:** `1.0000` (100.00%)
- **Selective Macro F1:** `0.9449` (vs `0.9383` v2) | **Selective Accuracy:** `0.9465` | **Coverage:** `0.9407`
- **End-to-End Accuracy:** `0.8904` | **ECE:** `0.0406` | **Brier:** `0.1151`
- **2-Level Healthy/Unhealthy Triage:** `0.9918` accuracy at `0.9829` coverage

## Real-World Field Holdout (`test_field` — PlantDoc Official Test, `n=220`)
- **Leaf Acceptance Recall:** `0.9909` (vs `0.9865` v2)
- **Selective Macro F1:** `0.6489` (vs `0.5220` v2 — **+12.69 pts**)
- **Selective Accuracy:** `0.7604` | **Coverage:** `0.4364` | **End-to-End Accuracy:** `0.3318` (vs `0.2883` v2)
- **2-Level Healthy/Unhealthy Triage:** **`0.9310` accuracy at `0.9227` coverage**

## Unseen-Crop OOD Holdout (`test_ood` — AgML Rice `CC-BY-4.0`, `n=81`)
- **Leaf Acceptance Recall:** `0.9136`
- **OOD Distance Rejected Rate:** **`0.9506`** (`unknown_diagnosis_false_acceptance = 0.0494`)
