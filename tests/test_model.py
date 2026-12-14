"""Tests for model architecture, frozen backbone mode, loss masking, and decision gates."""

from __future__ import annotations

import torch
import torch.nn as nn
from PIL import Image

from ml.model import (
    InferenceBundle,
    LeafGuardModel,
    build_eval_transform,
    load_labels_config,
    load_model_config,
    predict_pil_image,
)


def test_model_shapes_and_frozen_backbone_eval_mode() -> None:
    cfg = load_model_config()
    n_cls = cfg["num_disease_classes"]
    model = LeafGuardModel(num_disease_classes=n_cls, pretrained=False)
    model.freeze_backbone()
    model.train(True)
    assert not model.features.training
    assert model.leaf_head.training
    assert model.disease_head.training

    x = torch.randn(4, 3, 224, 224)
    leaf_logit, dis_logits, feats = model(x)
    assert leaf_logit.shape == (4, 1)
    assert dis_logits.shape == (4, n_cls)
    assert feats.shape == (4, 576)


def test_masked_disease_loss_handles_empty_disease_batch() -> None:
    cfg = load_model_config()
    n_cls = cfg["num_disease_classes"]
    model = LeafGuardModel(num_disease_classes=n_cls, pretrained=False)
    x = torch.randn(3, 3, 224, 224)
    y_leaf = torch.tensor([0.0, 0.0, 0.0])
    y_dis = torch.tensor([-1, -1, -1], dtype=torch.long)

    leaf_logit, dis_logits, _ = model(x)
    l_loss = nn.BCEWithLogitsLoss()(leaf_logit.squeeze(-1), y_leaf)
    d_loss = (
        nn.CrossEntropyLoss(ignore_index=-1)(dis_logits, y_dis)
        if (y_dis >= 0).any()
        else torch.tensor(0.0)
    )
    total = l_loss + d_loss
    assert not torch.isnan(total)
    total.backward()


def test_preprocess_parity_deterministic() -> None:
    tf = build_eval_transform()
    img = Image.new("RGB", (300, 240), color=(70, 140, 60))
    t1 = tf(img)
    t2 = tf(img)
    assert torch.allclose(t1, t2)
    assert t1.shape == (3, 224, 224)


def test_decision_threshold_boundaries() -> None:
    cfg = load_model_config()
    labels = load_labels_config()
    n_cls = cfg["num_disease_classes"]
    model = LeafGuardModel(num_disease_classes=n_cls, pretrained=False)
    model.eval()

    # Force deterministic logits by setting biases
    with torch.no_grad():
        for p in model.parameters():
            p.zero_()
        # Set leaf_head bias to -2.0 -> sigmoid(-2) ~ 0.119 -> NON_LEAF
        model.leaf_head[-1].bias.fill_(-2.0)

    bundle = InferenceBundle(
        model=model,
        config=cfg,
        labels=labels,
        thresholds={
            "calibrated": True,
            "leaf_gate": {"reject_threshold": 0.35, "accept_threshold": 0.65},
            "disease_gate": {"temperature": 1.0, "min_confidence": 0.50, "min_margin": 0.10, "max_ood_distance": 0.30},
        },
        transform=build_eval_transform(cfg),
        prototypes=torch.eye(n_cls, 576),
        artifact_sha256="0" * 64,
        artifact_bytes=1024,
    )
    img = Image.new("RGB", (224, 224), color=(50, 120, 50))
    res_non = predict_pil_image(bundle, img)
    assert res_non["status"] == "NON_LEAF"
    assert res_non["diagnosis_status"] == "NOT_APPLICABLE"

    with torch.no_grad():
        model.leaf_head[-1].bias.fill_(0.0)  # sigmoid(0) = 0.5 -> UNCERTAIN
    res_unc = predict_pil_image(bundle, img)
    assert res_unc["status"] == "UNCERTAIN"
    assert res_unc["diagnosis_status"] == "UNCERTAIN"

    with torch.no_grad():
        model.leaf_head[-1].bias.fill_(3.0)  # sigmoid(3) ~ 0.95 -> LEAF_DETECTED
        model.disease_head[-1].bias[0] = 4.0  # high confidence class 0
    # Zero features -> cosine sim 0 -> ood_distance 1.0 > 0.30 -> UNSUPPORTED
    res_ood = predict_pil_image(bundle, img)
    assert res_ood["status"] == "LEAF_DETECTED"
    assert res_ood["diagnosis_status"] == "UNSUPPORTED"


def test_multi_backbone_shapes() -> None:
    for backbone_name, expected_dim in [("mobilenet_v3_large", 960), ("efficientnet_b0", 1280)]:
        m = LeafGuardModel(num_disease_classes=10, pretrained=False, backbone=backbone_name)
        m.eval()
        x = torch.randn(2, 3, 224, 224)
        leaf_logit, dis_logits, feats = m(x)
        assert leaf_logit.shape == (2, 1)
        assert dis_logits.shape == (2, 10)
        assert feats.shape == (2, expected_dim)


def test_health_triage_aggregation() -> None:
    from ml.model import _compute_health_triage

    classes = [
        {"canonical_label": "tomato_early_blight", "disease": "Early blight"},
        {"canonical_label": "tomato_late_blight", "disease": "Late blight"},
        {"canonical_label": "tomato_healthy", "disease": "Healthy"},
    ]
    # Split unhealthy mass (0.45 + 0.45 = 0.90) -> UNHEALTHY even though top1=0.45 is low margin
    status_u, score_u = _compute_health_triage(torch.tensor([0.45, 0.45, 0.10]), classes, min_health_confidence=0.85)
    assert status_u == "UNHEALTHY"
    assert score_u >= 0.89
    status_h, score_h = _compute_health_triage(torch.tensor([0.05, 0.05, 0.90]), classes, min_health_confidence=0.85)
    assert status_h == "HEALTHY"
    assert score_h >= 0.89


def test_leaf_detector_interface() -> None:
    from ml.detector import build_leaf_detector, detect_leaf_boxes

    det = build_leaf_detector(pretrained_backbone=False)
    det.eval()
    img = Image.new("RGB", (320, 320), color=(40, 110, 40))
    boxes = detect_leaf_boxes(det, img, score_threshold=0.99)
    assert isinstance(boxes, list)
