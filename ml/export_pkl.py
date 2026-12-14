"""Export a pure-NumPy-state .pkl artifact from the validated .pt weights and verify parity."""

from __future__ import annotations

import hashlib
import json
import pickle
from pathlib import Path

import numpy as np
import torch

from ml.model import ARTIFACTS_DIR, ROOT_DIR, load_inference_bundle, load_model_config

REPORTS_DIR = ROOT_DIR / "reports"


def export_state_pkl(
    pt_path: Path | None = None,
    out_path: Path | None = None,
) -> dict[str, object]:
    """Serialize pure state_dict NumPy arrays + metadata into a clean .pkl and verify parity."""
    cfg = load_model_config()
    bundle = load_inference_bundle(weights_path=pt_path, device="cpu", verify_manifest=(pt_path is None))
    dst = out_path or (ARTIFACTS_DIR / "leafguard_effb0_state.pkl")
    dst.parent.mkdir(parents=True, exist_ok=True)

    payload = {
        "format": "leafguard_numpy_state_pkl_v1",
        "model_version": cfg["model_version"],
        "backbone": cfg["backbone"],
        "num_disease_classes": int(cfg["num_disease_classes"]),
        "hidden_dim": int(cfg["hidden_dim"]),
        "state_dict": {k: v.detach().cpu().numpy() for k, v in bundle.model.state_dict().items()},
        "ood_prototypes": bundle.prototypes.detach().cpu().numpy() if bundle.prototypes is not None else None,
    }
    dst.write_bytes(pickle.dumps(payload, protocol=pickle.HIGHEST_PROTOCOL))
    sha256 = hashlib.sha256(dst.read_bytes()).hexdigest()

    # Parity check against original .pt bundle
    pkl_bundle = load_inference_bundle(
        weights_path=dst,
        device="cpu",
        verify_manifest=False,
        allow_trusted_pkl=True,
    )
    rng = np.random.default_rng(42)
    x = torch.from_numpy(rng.standard_normal((4, 3, 224, 224), dtype=np.float32))
    with torch.inference_mode():
        l1, d1, f1 = bundle.model(x)
        l2, d2, f2 = pkl_bundle.model(x)

    report = {
        "source_pt": str(pt_path or (ARTIFACTS_DIR / "leafguard_effb0.pt")),
        "pkl_path": str(dst),
        "pkl_bytes": dst.stat().st_size,
        "pkl_mb": round(dst.stat().st_size / (1024**2), 3),
        "pkl_sha256": sha256,
        "max_abs_diff_leaf_logit": float((l1 - l2).abs().max().item()),
        "max_abs_diff_disease_logits": float((d1 - d2).abs().max().item()),
        "max_abs_diff_features": float((f1 - f2).abs().max().item()),
        "top1_match": bool((d1.argmax(dim=-1) == d2.argmax(dim=-1)).all().item()),
    }
    REPORTS_DIR.mkdir(parents=True, exist_ok=True)
    (REPORTS_DIR / "pkl_parity_report.json").write_text(json.dumps(report, indent=2), encoding="utf-8")
    return report


if __name__ == "__main__":
    rep = export_state_pkl()
    print(json.dumps(rep, indent=2))
