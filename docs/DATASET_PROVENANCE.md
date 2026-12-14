# LeafGuard AI — Dataset & Model Provenance and Commercial Rights

**Last Reviewed:** 2026-12-14  
**Policy:** Public availability does not imply commercial client redistribution rights. Datasets or checkpoints with unclear, academic-only, or non-commercial (`NC`) terms are segregated from client-deliverable production artifacts until legal/client clearance.

---

## 1. Datasets Used in Current Baseline

| Dataset | Source | License / Terms | Commercial Status | Role in Baseline |
|---|---|---|---|---|
| **PlantVillage (Color)** | `github.com/spMohanty/PlantVillage-Dataset` | CC0 / Public Domain (original paper & repo) | **Permissive** (retain attribution) | 38 supported crop-disease classes (studio backgrounds) |
| **PlantDoc** | `github.com/pratikkayal/PlantDoc-Dataset` | CC BY 4.0 | **Permissive with attribution** | Natural-background field training & `test_field` (222 images) |
| **COCO `val2017`** | `cocodataset.org` | Annotations: CC BY 4.0; Images: per-image Flickr CC licenses | **Mixed** (do not redistribute raw images; derived weights only) | Verified non-leaf ordinary, hard negatives, and plain-bg objects |

## 2. Candidate Indian Crop & Field Datasets (Under Investigation)

| Dataset | Source | Target Crops | Expected License / Caveat | Integration Gate |
|---|---|---|---|---|
| **PlantDoc Object Detection** | `github.com/pratikkayal/PlantDoc-Object-Detection-Dataset` | Leaf/plant bounding boxes | CC BY 4.0 (permissive with attribution) | Verified for localization training/eval |
| **AgML Rice Leaf Disease 2** | `huggingface.co/datasets/Project-AgML/rice_leaf_disease_classification_2` | Rice / Paddy | CC BY 4.0 (permissive with attribution) | Verified for `cal_ood`/`test_ood` & rice expansion |
| **Paddy Doctor** | `paddydoc.github.io/dataset/` | Rice / Paddy (10+ conditions) | Academic / CC BY 4.0 (verify exact repo license before bundling) | Candidate for initial Indian rice expansion |
| **ICAR Rice & Maize** | `aikosh.indiaai.gov.in` | Rice, Maize | Government / IndiaAI portal terms (check commercial clause) | Pending manual portal terms review |
| **PlantWild** | `tqwei05.github.io/PlantWild/` | Wild/field plant diseases | Research-focused dataset (check NC/research restrictions) | Research benchmark only until cleared |
| **Indian Multi-Crop** | `data.mendeley.com/datasets/8fr7grr73p/1` | Multi-crop Indian leaves | Mendeley Data (commonly CC BY 4.0 or CC BY-NC 4.0 — verify) | Pending verification |

## 3. Candidate Pretrained Models & Detectors

| Model / Checkpoint | Source | License | Commercial Eligibility |
|---|---|---|---|
| `MobileNetV3-Small` / `Large` | `torchvision.models` | BSD-3-Clause | **Yes** |
| `EfficientNet-B0` | `torchvision.models` | BSD-3-Clause | **Yes** |
| `rodynaemad/plant-disease-dinov2-small` | HuggingFace | `CC-BY-SA-4.0` (ShareAlike) | **ShareAlike** — benchmarked (`30.06%` field macro F1); not selected |
| `KumarjitC/plantulus-doctor` | HuggingFace | `MIT` | **Yes** — benchmarked (`38.42%` field macro F1, `37.77%` acc); not selected |
| `SSDLite320-MobileNetV3-Large` | `torchvision.models.detection` | `BSD-3-Clause` | **Yes** — selected candidate for plant/leaf localization |
| Ultralytics YOLO (e.g. YOLOv8n/v11n) | Ultralytics | **AGPL-3.0** (commercial license required for closed source) | **Restricted** unless AGPL-compliant or commercial license acquired |
