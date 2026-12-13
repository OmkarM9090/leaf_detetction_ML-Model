"""Minimal example: using LeafGuardClient directly in a Python application."""

from pathlib import Path
from leafguard_sdk import LeafGuardClient

client = LeafGuardClient(device="cpu")
print("Model info:", client.model_info()["model_version"], "classes:", client.model_info()["num_classes"])

sample = Path("data/cleaned")
if sample.exists():
    first_img = next(sample.rglob("*.jpg"), None)
    if first_img:
        out = client.predict_image(first_img)
        print("Prediction:", out.status, out.diagnosis_status, out.canonical_label, out.leaf_score, out.inference_ms)
        if out.advisory:
            print("Advisory:", out.advisory.disease_name, "| Sources:", out.advisory.sources)
