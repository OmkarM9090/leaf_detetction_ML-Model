# LeafGuard AI — Model Card

## Model Details
- **Primary Classifier (`leafguard-effb0-v3.0.0`):** `torchvision.models.efficientnet_b0` (`BSD-3-Clause`, `EfficientNet_B0_Weights.DEFAULT` initialization) with shared 1280-d pooled features and two MLP heads (`1280 -> 128`):
  1. Binary botanical leaf verification head (`leaf_head`: 1280 → 128 → 1)
  2. 38-way joint crop/disease head (`disease_head`: 1280 → 128 → 38) + 2-level Healthy/Unhealthy triage (`health_status`)
- **Classifier Artifacts:**
  - PyTorch (`weights_only=True`): `artifacts/leafguard_effb0.pt` (`17,839,433` bytes / `17.01 MB`, SHA-256 `54ed72f0f599e79d94fed6b8d695c9b146c56620a77159de74ac353439993590`)
  - ONNX (`opset_version=18`): `artifacts/leafguard_effb0.onnx` (`17,353,196` bytes / `16.55 MB`, CPU `p50 = 23.10 ms`)
  - Preserved Rollback Baseline: `artifacts/leafguard_mv3small.pt` (`4,837,442` bytes / `4.61 MB`)
- **Optional Leaf Localization Detector:** `SSDLite320-MobileNetV3-Large` (`BSD-3-Clause`, 1-class `leaf`) saved at `artifacts/leafguard_ssdlite_leaf.pt` (`9,112,261` bytes / `8.69 MB`), trained on `PlantDoc-Object-Detection-Dataset` (`CC-BY-4.0`, `AP@0.5 = 87.95%`).
- **Intended Use:** Visual leaf localization, Healthy/Unhealthy triage, and screening of 38 supported crop/disease classes across 14 plant species. Not a laboratory diagnosis.

## Verified Evaluation Summary (`v3.0.0`)
- **`test_controlled (n=1,208)`:** Leaf recall `100.00%`, Non-leaf specificity `98.95%`, Hard-negative rejection `100.00%`, Selective macro F1 `94.49%` (cov `94.07%`), Healthy/Unhealthy triage `99.18%` (`cov 98.29%`).
- **`test_field (PlantDoc, n=220)`:** Leaf recall `99.09%`, Selective macro F1 `64.89%` (up from `52.20%` baseline), Selective acc `76.04%`, **2-level Healthy/Unhealthy triage `93.10%` (`cov 92.27%`)**.
- **`test_ood (AgML Rice, n=81)`:** Leaf recall `91.36%`, **OOD rejection rate `95.06%`** (`false_accept 4.94%`).

## Supported Scope (38 Classes across 14 Crops)
Apple (4), Blueberry (1), Cherry (2), Corn (4), Grape (4), Orange (1), Peach (2), Bell Pepper (2), Potato (3), Raspberry (1), Soybean (1), Squash (1), Strawberry (2), Tomato (10). Exact canonical IDs are listed in `configs/labels.json`.

## Limitations & Failure Modes
- **Whole-image classification only:** No multi-leaf bounding boxes, localization, or severity percentages.
- **Replica ambiguity:** A standard RGB photograph cannot always distinguish a real botanical leaf from a high-detail artificial leaf replica.
- **Domain shift:** Models trained primarily on PlantVillage controlled backgrounds can degrade on cluttered field photos (reported separately on PlantDoc official test).
- **OOD rejection:** Temperature-scaled confidence, top-2 margin, and prototype cosine distance provide a heuristic OOD guard, not a mathematical guarantee of rejecting all unseen plant species/diseases.
