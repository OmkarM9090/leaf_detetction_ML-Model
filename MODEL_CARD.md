# LeafGuard AI — Model Card

## Model Details
- **Architecture:** `torchvision.models.mobilenet_v3_small` (`MobileNet_V3_Small_Weights.DEFAULT` ImageNet-1K initialization) with shared 576-d pooled features and two lightweight MLP heads:
  1. Binary botanical leaf verification head (`leaf_head`: 576 → 192 → 1)
  2. 38-way joint crop/disease head (`disease_head`: 576 → 192 → 38)
- **Format:** PyTorch `weights_only=True` state dict (`artifacts/leafguard_mv3small.pt`, 4.61 MB) including L2-normalized class feature prototypes for OOD distance gating.
- **Intended Use:** Visual screening of a single dominant botanical leaf photo and triage of 38 supported crop/disease classes across 14 plant species. Not a laboratory diagnosis.

## Supported Scope (38 Classes across 14 Crops)
Apple (4), Blueberry (1), Cherry (2), Corn (4), Grape (4), Orange (1), Peach (2), Bell Pepper (2), Potato (3), Raspberry (1), Soybean (1), Squash (1), Strawberry (2), Tomato (10). Exact canonical IDs are listed in `configs/labels.json`.

## Limitations & Failure Modes
- **Whole-image classification only:** No multi-leaf bounding boxes, localization, or severity percentages.
- **Replica ambiguity:** A standard RGB photograph cannot always distinguish a real botanical leaf from a high-detail artificial leaf replica.
- **Domain shift:** Models trained primarily on PlantVillage controlled backgrounds can degrade on cluttered field photos (reported separately on PlantDoc official test).
- **OOD rejection:** Temperature-scaled confidence, top-2 margin, and prototype cosine distance provide a heuristic OOD guard, not a mathematical guarantee of rejecting all unseen plant species/diseases.
