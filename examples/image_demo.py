"""Classroom Demo 1: Single-image leaf detection, health triage, and disease classification."""

from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

ROOT_DIR = Path(__file__).resolve().parent.parent
if str(ROOT_DIR) not in sys.path:
    sys.path.insert(0, str(ROOT_DIR))

from leafguard_sdk import LeafGuardClient


def main() -> None:
    parser = argparse.ArgumentParser(description="LeafGuard AI — Single Image Demo")
    parser.add_argument("--image", type=Path, required=True, help="Path to a leaf or non-leaf image.")
    parser.add_argument("--detect", action="store_true", help="Enable optional SSDLite320 leaf bounding boxes.")
    parser.add_argument("--json", action="store_true", help="Print full JSON output.")
    args = parser.parse_args()

    client = LeafGuardClient(enable_detector=args.detect)
    res = client.predict_image(args.image, include_advisory=True)

    if args.json:
        from dataclasses import asdict
        print(json.dumps(asdict(res), indent=2, default=str))
        return

    print(f"Model        : {res.model_version} ({client.model_info()['inference_mode']})")
    print(f"Image        : {args.image}")
    print(f"Leaf Status  : {res.status} (leaf_score={res.leaf_score})")
    print(f"Leaf Health  : {res.health_status} (health_score={res.health_score})")
    print(f"Diagnosis    : {res.diagnosis_status}")
    if res.diagnosis_status == "SUPPORTED":
        print(f"Crop/Disease : {res.crop} — {res.disease} ({(res.disease_score or 0)*100:.1f}%)")
    print(f"Reason       : {res.reason}")
    print(f"Latency      : {res.inference_ms:.2f} ms")
    if res.localization:
        print(f"Leaf Boxes   : {res.localization}")
    if res.quality_warnings:
        print(f"Warnings     : {'; '.join(res.quality_warnings)}")
    if res.advisory:
        print(f"Guidance     : {res.advisory.prevention[0] if res.advisory.prevention else res.advisory.disclaimer}")


if __name__ == "__main__":
    main()
