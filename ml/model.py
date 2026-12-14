"""Compact MobileNetV3-Small dual-head model, preprocessing, and safetensors I/O."""

from __future__ import annotations

import hashlib
import io
import json
import pickle
from dataclasses import dataclass
from pathlib import Path
from typing import Any

import torch
import torch.nn as nn
from PIL import Image
from torchvision import transforms
from torchvision.models import (
    EfficientNet_B0_Weights,
    MobileNet_V3_Large_Weights,
    MobileNet_V3_Small_Weights,
    efficientnet_b0,
    mobilenet_v3_large,
    mobilenet_v3_small,
)

ROOT_DIR = Path(__file__).resolve().parent.parent
CONFIGS_DIR = ROOT_DIR / "configs"
ARTIFACTS_DIR = ROOT_DIR / "artifacts"


def load_json(path: Path) -> dict[str, Any]:
    """Load a UTF-8 JSON file."""
    with path.open("r", encoding="utf-8") as f:
        return json.load(f)


def load_model_config(path: Path | None = None) -> dict[str, Any]:
    """Load model configuration."""
    return load_json(path or CONFIGS_DIR / "model_config.json")


def load_labels_config(path: Path | None = None) -> dict[str, Any]:
    """Load canonical disease label definitions and source mappings."""
    return load_json(path or CONFIGS_DIR / "labels.json")


def load_thresholds_config(path: Path | None = None) -> dict[str, Any]:
    """Load calibrated decision thresholds."""
    return load_json(path or CONFIGS_DIR / "thresholds.json")


def build_eval_transform(cfg: dict[str, Any] | None = None) -> transforms.Compose:
    """Deterministic evaluation and inference transform matching ImageNet MobileNetV3-Small."""
    cfg = cfg or load_model_config()
    prep = cfg["preprocessing"]
    return transforms.Compose(
        [
            transforms.Resize(prep["resize_size"], interpolation=transforms.InterpolationMode.BILINEAR),
            transforms.CenterCrop(prep["image_size"]),
            transforms.ToTensor(),
            transforms.Normalize(mean=prep["mean"], std=prep["std"]),
        ]
    )


def build_train_transform(cfg: dict[str, Any] | None = None) -> transforms.Compose:
    """Training-only augmentation: preserves diagnostic leaf color while adding geometric/lighting variety."""
    cfg = cfg or load_model_config()
    prep = cfg["preprocessing"]
    return transforms.Compose(
        [
            transforms.RandomResizedCrop(
                prep["image_size"],
                scale=(0.75, 1.0),
                ratio=(0.85, 1.15),
                interpolation=transforms.InterpolationMode.BILINEAR,
            ),
            transforms.RandomHorizontalFlip(p=0.5),
            transforms.RandomVerticalFlip(p=0.2),
            transforms.RandomRotation(degrees=20),
            # Light brightness/contrast only; avoid hue/saturation shifts that erase blight/spot symptoms.
            transforms.ColorJitter(brightness=0.12, contrast=0.12),
            transforms.ToTensor(),
            transforms.Normalize(mean=prep["mean"], std=prep["std"]),
        ]
    )


_BACKBONE_SPECS: dict[str, tuple[Any, Any, int]] = {
    "mobilenet_v3_small": (mobilenet_v3_small, MobileNet_V3_Small_Weights.DEFAULT, 576),
    "mobilenet_v3_large": (mobilenet_v3_large, MobileNet_V3_Large_Weights.DEFAULT, 960),
    "efficientnet_b0": (efficientnet_b0, EfficientNet_B0_Weights.DEFAULT, 1280),
}


class LeafGuardModel(nn.Module):
    """Shared backbone (MobileNetV3 / EfficientNet) with binary leaf gate and K-way disease head."""

    def __init__(
        self,
        num_disease_classes: int = 7,
        hidden_dim: int = 128,
        dropout: float = 0.2,
        pretrained: bool = True,
        backbone: str = "mobilenet_v3_small",
    ) -> None:
        super().__init__()
        if backbone not in _BACKBONE_SPECS:
            raise ValueError(f"Unsupported backbone '{backbone}'. Choose from: {sorted(_BACKBONE_SPECS)}")
        builder, default_weights, feature_dim = _BACKBONE_SPECS[backbone]
        weights = default_weights if pretrained else None
        net = builder(weights=weights)
        self.backbone_name = backbone
        self.features = net.features
        self.avgpool = net.avgpool
        self.feature_dim = feature_dim
        self.num_disease_classes = num_disease_classes

        self.leaf_head = nn.Sequential(
            nn.Linear(self.feature_dim, hidden_dim),
            nn.Hardswish(),
            nn.Dropout(p=dropout),
            nn.Linear(hidden_dim, 1),
        )
        self.disease_head = nn.Sequential(
            nn.Linear(self.feature_dim, hidden_dim),
            nn.Hardswish(),
            nn.Dropout(p=dropout),
            nn.Linear(hidden_dim, num_disease_classes),
        )
        self._frozen_backbone = False

    def freeze_backbone(self) -> None:
        """Freeze all backbone feature parameters and set backbone to eval mode."""
        for param in self.features.parameters():
            param.requires_grad = False
        self.features.eval()
        self._frozen_backbone = True

    def unfreeze_last_blocks(self, num_blocks: int = 2) -> list[int]:
        """Unfreeze the last `num_blocks` stages of `self.features` for partial fine-tuning."""
        total = len(self.features)
        start_idx = max(0, total - num_blocks)
        for idx, block in enumerate(self.features):
            req = idx >= start_idx
            for param in block.parameters():
                param.requires_grad = req
        self._frozen_backbone = False
        return list(range(start_idx, total))

    def train(self, mode: bool = True) -> "LeafGuardModel":
        """Keep frozen backbone in eval mode so BatchNorm running stats are not perturbed."""
        super().train(mode)
        if mode and self._frozen_backbone:
            self.features.eval()
        return self

    def forward_features(self, x: torch.Tensor) -> torch.Tensor:
        """Extract 576-d pooled features."""
        x = self.features(x)
        x = self.avgpool(x)
        return torch.flatten(x, 1)

    def forward(self, x: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
        """Return (leaf_logit [B, 1], disease_logits [B, K], pooled_features [B, 576])."""
        feats = self.forward_features(x)
        leaf_logit = self.leaf_head(feats)
        disease_logits = self.disease_head(feats)
        return leaf_logit, disease_logits, feats


@dataclass
class InferenceBundle:
    """Loaded model, config, labels, thresholds, and optional class prototypes."""

    model: LeafGuardModel
    config: dict[str, Any]
    labels: dict[str, Any]
    thresholds: dict[str, Any]
    transform: transforms.Compose
    prototypes: torch.Tensor | None
    artifact_sha256: str
    artifact_bytes: int


def compute_sha256(path: Path) -> str:
    """Compute SHA-256 hex digest of a file."""
    h = hashlib.sha256()
    with path.open("rb") as f:
        for chunk in iter(lambda: f.read(65536), b""):
            h.update(chunk)
    return h.hexdigest()


def save_inference_artifact(
    model: LeafGuardModel,
    weights_path: Path,
    prototypes: torch.Tensor | None = None,
) -> dict[str, Any]:
    """Save weights-only state_dict artifact (plus optional class prototypes) and return checksum info."""
    weights_path.parent.mkdir(parents=True, exist_ok=True)
    state = {k: v.detach().cpu().contiguous() for k, v in model.state_dict().items()}
    if prototypes is not None:
        state["ood_prototypes"] = prototypes.detach().cpu().contiguous()
    torch.save(state, weights_path)
    sha256 = compute_sha256(weights_path)
    size_bytes = weights_path.stat().st_size
    return {"path": str(weights_path), "sha256": sha256, "bytes": size_bytes}


def load_inference_bundle(
    weights_path: Path | None = None,
    config_path: Path | None = None,
    labels_path: Path | None = None,
    thresholds_path: Path | None = None,
    manifest_path: Path | None = None,
    device: str = "cpu",
    verify_manifest: bool = True,
    allow_trusted_pkl: bool = False,
) -> InferenceBundle:
    """Load weights_only state_dict safely, verify manifest & schema compatibility, and prepare inference bundle."""
    cfg = load_model_config(config_path)
    labels = load_labels_config(labels_path)
    thresholds = load_thresholds_config(thresholds_path)

    if len(labels["disease_classes"]) != cfg["num_disease_classes"]:
        raise ValueError(
            f"Config mismatch: model_config num_disease_classes={cfg['num_disease_classes']} "
            f"!= labels.json count={len(labels['disease_classes'])}."
        )

    m_path = manifest_path or (ARTIFACTS_DIR / "manifest.json")
    default_filename = "leafguard_mv3small.pt"
    if weights_path is None and m_path.exists():
        default_filename = load_json(m_path).get("artifact_filename", default_filename)
    w_path = weights_path or (ARTIFACTS_DIR / default_filename)
    if not w_path.exists():
        raise FileNotFoundError(f"Model artifact not found: {w_path}")

    actual_sha256 = compute_sha256(w_path)
    actual_bytes = w_path.stat().st_size

    m_path = manifest_path or (w_path.parent / "manifest.json")
    if verify_manifest and m_path.exists():
        manifest = load_json(m_path)
        if manifest.get("sha256") and manifest["sha256"] != actual_sha256:
            raise ValueError(
                f"Artifact SHA-256 mismatch: expected {manifest['sha256'][:12]}, got {actual_sha256[:12]}."
            )
        if manifest.get("model_version") and manifest["model_version"] != cfg["model_version"]:
            raise ValueError(
                f"Model version mismatch: manifest={manifest['model_version']} != config={cfg['model_version']}."
            )
        if manifest.get("num_disease_classes") and int(manifest["num_disease_classes"]) != cfg["num_disease_classes"]:
            raise ValueError(
                f"Class count mismatch: manifest={manifest['num_disease_classes']} != config={cfg['num_disease_classes']}."
            )

    if w_path.suffix.lower() == ".pkl":
        if not allow_trusted_pkl:
            raise ValueError(
                "Refusing to load .pkl without allow_trusted_pkl=True. "
                "Prefer .pt (weights_only=True) or .onnx for untrusted paths."
            )
        payload = pickle.loads(w_path.read_bytes())
        if not isinstance(payload, dict) or payload.get("format") != "leafguard_numpy_state_pkl_v1":
            raise ValueError("Invalid LeafGuard .pkl artifact schema.")
        state = {k: torch.from_numpy(v.copy()) for k, v in payload["state_dict"].items()}
        proto_np = payload.get("ood_prototypes")
        prototypes = torch.from_numpy(proto_np.copy()) if proto_np is not None else None
    else:
        state = torch.load(io.BytesIO(w_path.read_bytes()), map_location=device, weights_only=True)
        prototypes = state.pop("ood_prototypes", None)
    model = LeafGuardModel(
        num_disease_classes=cfg["num_disease_classes"],
        hidden_dim=cfg["hidden_dim"],
        dropout=cfg["dropout"],
        pretrained=False,
        backbone=cfg.get("backbone", "mobilenet_v3_small"),
    )
    model.load_state_dict(state, strict=True)
    model.to(device)
    model.eval()

    return InferenceBundle(
        model=model,
        config=cfg,
        labels=labels,
        thresholds=thresholds,
        transform=build_eval_transform(cfg),
        prototypes=prototypes.to(device) if prototypes is not None else None,
        artifact_sha256=actual_sha256,
        artifact_bytes=actual_bytes,
    )


def _compute_health_triage(
    probs: torch.Tensor,
    classes: list[dict[str, Any]],
    min_health_confidence: float = 0.85,
) -> tuple[str, float]:
    """Aggregate class probabilities into 2-level leaf health triage (HEALTHY / UNHEALTHY / UNCERTAIN)."""
    healthy_indices = [
        idx for idx, cls in enumerate(classes)
        if str(cls.get("disease", "")).strip().lower() == "healthy"
        or str(cls.get("canonical_label", "")).endswith("_healthy")
    ]
    if not healthy_indices:
        return "UNCERTAIN", 0.0
    p_healthy = float(probs[healthy_indices].sum().item())
    p_unhealthy = max(0.0, min(1.0, 1.0 - p_healthy))
    if p_healthy >= min_health_confidence:
        return "HEALTHY", round(p_healthy, 4)
    if p_unhealthy >= min_health_confidence:
        return "UNHEALTHY", round(p_unhealthy, 4)
    return "UNCERTAIN", round(max(p_healthy, p_unhealthy), 4)


def predict_pil_image(
    bundle: InferenceBundle,
    image: Image.Image,
    device: str = "cpu",
) -> dict[str, Any]:
    """Run deterministic inference and calibrated leaf/disease/OOD gates on a single RGB PIL Image."""
    tensor = bundle.transform(image).unsqueeze(0).to(device)
    with torch.inference_mode():
        leaf_logit, disease_logits, feats = bundle.model(tensor)
        leaf_score = float(torch.sigmoid(leaf_logit.squeeze()).item())

        leaf_gate = bundle.thresholds["leaf_gate"]
        dis_gate = bundle.thresholds["disease_gate"]
        temperature = float(dis_gate.get("temperature", 1.0))
        scaled_logits = disease_logits / max(temperature, 1e-4)
        probs = torch.softmax(scaled_logits, dim=-1).squeeze(0)
        top2 = torch.topk(probs, k=min(2, probs.numel()))
        top1_idx = int(top2.indices[0].item())
        top1_prob = float(top2.values[0].item())
        top2_prob = float(top2.values[1].item()) if top2.values.numel() > 1 else 0.0
        margin = top1_prob - top2_prob

        ood_distance: float | None = None
        if bundle.prototypes is not None:
            feat_norm = torch.nn.functional.normalize(feats, dim=-1)
            proto_norm = torch.nn.functional.normalize(bundle.prototypes, dim=-1)
            cos_sim = torch.matmul(feat_norm, proto_norm.T).squeeze(0)
            ood_distance = float(1.0 - cos_sim.max().item())

    calibrated = bool(bundle.thresholds.get("calibrated", False))
    reject_t = float(leaf_gate["reject_threshold"])
    accept_t = float(leaf_gate["accept_threshold"])

    if leaf_score < reject_t:
        return {
            "status": "NON_LEAF",
            "is_leaf": False,
            "leaf_score": round(leaf_score, 4),
            "health_status": "NOT_APPLICABLE",
            "health_score": None,
            "diagnosis_status": "NOT_APPLICABLE",
            "crop": None,
            "disease": None,
            "disease_score": None,
            "calibrated": {"leaf_gate": calibrated, "disease_temperature": temperature if calibrated else None},
            "reason": "No botanical leaf detected above rejection threshold.",
            "ood_distance": round(ood_distance, 4) if ood_distance is not None else None,
        }

    if leaf_score < accept_t:
        return {
            "status": "UNCERTAIN",
            "is_leaf": None,
            "leaf_score": round(leaf_score, 4),
            "health_status": "UNCERTAIN",
            "health_score": None,
            "diagnosis_status": "UNCERTAIN",
            "crop": None,
            "disease": None,
            "disease_score": None,
            "calibrated": {"leaf_gate": calibrated, "disease_temperature": temperature if calibrated else None},
            "reason": "Leaf presence is uncertain; please provide a clearer photo of a single dominant leaf.",
            "ood_distance": round(ood_distance, 4) if ood_distance is not None else None,
        }

    # Leaf accepted; compute 2-level health triage and disease confidence/margin/OOD gates.
    classes = bundle.labels["disease_classes"]
    predicted_cls = classes[top1_idx]
    min_conf = float(dis_gate["min_confidence"])
    min_margin = float(dis_gate["min_margin"])
    max_ood = dis_gate.get("max_ood_distance")
    min_health_conf = float(dis_gate.get("min_health_confidence", 0.85))
    health_status, health_score = _compute_health_triage(probs, classes, min_health_confidence=min_health_conf)

    if max_ood is not None and ood_distance is not None and ood_distance > float(max_ood):
        return {
            "status": "LEAF_DETECTED",
            "is_leaf": True,
            "leaf_score": round(leaf_score, 4),
            "health_status": "UNCERTAIN",
            "health_score": health_score,
            "diagnosis_status": "UNSUPPORTED",
            "crop": None,
            "disease": None,
            "disease_score": round(top1_prob, 4),
            "calibrated": {"leaf_gate": calibrated, "disease_temperature": temperature if calibrated else None},
            "reason": "Leaf detected, but visual features fall outside supported disease classes.",
            "ood_distance": round(ood_distance, 4),
        }

    if top1_prob < min_conf or margin < min_margin:
        triage_reason = (
            "Leaf detected and appears unhealthy/stressed, though exact disease species confidence is below threshold."
            if health_status == "UNHEALTHY"
            else (
                "Leaf detected and appears healthy, though exact crop species confidence is below threshold."
                if health_status == "HEALTHY"
                else "Leaf detected, but disease prediction confidence/margin is below acceptance threshold."
            )
        )
        return {
            "status": "LEAF_DETECTED",
            "is_leaf": True,
            "leaf_score": round(leaf_score, 4),
            "health_status": health_status,
            "health_score": health_score,
            "diagnosis_status": "UNCERTAIN",
            "crop": None,
            "disease": None,
            "disease_score": round(top1_prob, 4),
            "calibrated": {"leaf_gate": calibrated, "disease_temperature": temperature if calibrated else None},
            "reason": triage_reason,
            "ood_distance": round(ood_distance, 4) if ood_distance is not None else None,
        }

    return {
        "status": "LEAF_DETECTED",
        "is_leaf": True,
        "leaf_score": round(leaf_score, 4),
        "health_status": health_status,
        "health_score": health_score,
        "diagnosis_status": "SUPPORTED",
        "crop": predicted_cls["crop"],
        "disease": predicted_cls["disease"],
        "canonical_label": predicted_cls["canonical_label"],
        "disease_score": round(top1_prob, 4),
        "calibrated": {"leaf_gate": calibrated, "disease_temperature": temperature if calibrated else None},
        "reason": f"Supported visual screening match: {predicted_cls['display_name']}.",
        "ood_distance": round(ood_distance, 4) if ood_distance is not None else None,
    }
