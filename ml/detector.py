"""Optional 1-class leaf bounding-box detector (SSDLite320-MobileNetV3-Large)."""

from __future__ import annotations

import io
from functools import partial
from pathlib import Path
from typing import Any

import torch
from PIL import Image
from torchvision.models.detection import ssdlite320_mobilenet_v3_large
from torchvision.models.detection.ssdlite import SSDLiteClassificationHead
from torchvision.transforms import functional as TF

ROOT_DIR = Path(__file__).resolve().parent.parent
DEFAULT_DETECTOR_PATH = ROOT_DIR / "artifacts" / "leafguard_ssdlite_leaf.pt"


def build_leaf_detector(pretrained_backbone: bool = False) -> torch.nn.Module:
    """Build 2-class (background + leaf) SSDLite320-MobileNetV3-Large detector."""
    det = ssdlite320_mobilenet_v3_large(weights=None, weights_backbone=None if not pretrained_backbone else "DEFAULT")
    in_ch = [b[0][0].in_channels for b in det.head.classification_head.module_list]
    num_anchors = det.anchor_generator.num_anchors_per_location()
    det.head.classification_head = SSDLiteClassificationHead(
        in_ch,
        num_anchors,
        2,
        partial(torch.nn.BatchNorm2d, eps=0.001, momentum=0.03),
    )
    return det


def load_leaf_detector(weights_path: Path | None = None, device: str = "cpu") -> torch.nn.Module | None:
    """Load trained leaf detector weights safely if present, else return None."""
    w_path = weights_path or DEFAULT_DETECTOR_PATH
    if not w_path.exists():
        return None
    det = build_leaf_detector(pretrained_backbone=False)
    state = torch.load(io.BytesIO(w_path.read_bytes()), map_location=device, weights_only=True)
    det.load_state_dict(state, strict=True)
    det.to(device)
    det.eval()
    return det


def detect_leaf_boxes(
    detector: torch.nn.Module,
    image: Image.Image,
    score_threshold: float = 0.35,
    max_boxes: int = 10,
    device: str = "cpu",
) -> list[dict[str, Any]]:
    """Run leaf localization and return pixel boxes sorted by descending confidence."""
    rgb = image.convert("RGB")
    tensor = TF.to_tensor(rgb).to(device)
    with torch.inference_mode():
        out = detector([tensor])[0]
    boxes = out["boxes"].cpu()
    scores = out["scores"].cpu()
    results: list[dict[str, Any]] = []
    for box, score in zip(boxes, scores):
        sc = float(score.item())
        if sc < score_threshold:
            continue
        x1, y1, x2, y2 = [round(float(v), 1) for v in box.tolist()]
        results.append({"bbox": [x1, y1, x2, y2], "score": round(sc, 4), "label": "leaf"})
        if len(results) >= max_boxes:
            break
    return results
