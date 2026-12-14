"""Promote verified Colab v3.0.0 artifacts from artifacts_v3/ into artifacts/, configs/, and reports/."""

from __future__ import annotations

import hashlib
import json
import shutil
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
SRC = ROOT / "artifacts_v3"
ART = ROOT / "artifacts"
CFG = ROOT / "configs"
REP = ROOT / "reports"


def main() -> None:
    pt_src = SRC / "leafguard_effb0.pt"
    if not pt_src.exists():
        raise FileNotFoundError(f"Expected {pt_src}. Extract artifacts_v3_bundle.zip into {SRC} first.")

    ART.mkdir(parents=True, exist_ok=True)
    REP.mkdir(parents=True, exist_ok=True)

    for fn in ["leafguard_effb0.pt", "leafguard_effb0.onnx", "leafguard_ssdlite_leaf.pt"]:
        p = SRC / fn
        if p.exists():
            shutil.copy2(p, ART / fn)

    pt_dst = ART / "leafguard_effb0.pt"
    sha256 = hashlib.sha256(pt_dst.read_bytes()).hexdigest()
    size_bytes = pt_dst.stat().st_size

    manifest = {
        "manifest_version": "1.0.0",
        "model_version": "leafguard-effb0-v3.0.0",
        "artifact_filename": "leafguard_effb0.pt",
        "sha256": sha256,
        "bytes": size_bytes,
        "backbone": "efficientnet_b0",
        "num_disease_classes": 38,
        "labels_version": "2.0.0",
        "image_size": 224,
        "format": "pytorch_weights_only_pt",
    }
    (ART / "manifest.json").write_text(json.dumps(manifest, indent=2), encoding="utf-8")

    mcfg = json.loads((CFG / "model_config.json").read_text(encoding="utf-8"))
    mcfg["model_version"] = "leafguard-effb0-v3.0.0"
    mcfg["backbone"] = "efficientnet_b0"
    mcfg["weights"] = "EfficientNet_B0_Weights.DEFAULT"
    mcfg["feature_dim"] = 1280
    mcfg["hidden_dim"] = 128
    (CFG / "model_config.json").write_text(json.dumps(mcfg, indent=2), encoding="utf-8")

    for src_name, dst_path in [
        ("thresholds_v3.json", CFG / "thresholds.json"),
        ("evaluation_report_v3.json", REP / "evaluation_report.json"),
        ("onnx_benchmark_report.json", REP / "onnx_benchmark_report.json"),
        ("detector_report.json", REP / "detector_report.json"),
    ]:
        sp = SRC / src_name
        if sp.exists():
            shutil.copy2(sp, dst_path)

    print(f"Promoted {pt_dst.name} ({size_bytes} bytes, sha256={sha256[:12]}) successfully.")


if __name__ == "__main__":
    main()
