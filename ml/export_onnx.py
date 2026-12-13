"""Export LeafGuard AI PyTorch model to ONNX and benchmark numerical parity & CPU latency."""

from __future__ import annotations

import argparse
import json
import time
from pathlib import Path
from typing import Any

import numpy as np
import torch

from ml.model import ARTIFACTS_DIR, ROOT_DIR, load_inference_bundle

REPORTS_DIR = ROOT_DIR / "reports"


def export_and_benchmark_onnx(
    weights_path: Path | None = None,
    onnx_path: Path | None = None,
    runs: int = 40,
) -> dict[str, Any]:
    """Export PyTorch model to ONNX and verify numerical parity + CPU latency vs PyTorch."""
    bundle = load_inference_bundle(weights_path=weights_path, device="cpu")
    out_onnx = onnx_path or (ARTIFACTS_DIR / "leafguard_mv3small.onnx")
    out_onnx.parent.mkdir(parents=True, exist_ok=True)

    dummy = torch.randn(1, 3, 224, 224, dtype=torch.float32)
    torch.onnx.export(
        bundle.model,
        dummy,
        str(out_onnx),
        input_names=["image"],
        output_names=["leaf_logit", "disease_logits", "features"],
        dynamic_axes={"image": {0: "batch"}, "leaf_logit": {0: "batch"}, "disease_logits": {0: "batch"}, "features": {0: "batch"}},
        opset_version=18,
        dynamo=False,
    )
    onnx_bytes = out_onnx.stat().st_size

    report: dict[str, Any] = {
        "onnx_path": str(out_onnx),
        "onnx_bytes": onnx_bytes,
        "onnx_mb": round(onnx_bytes / (1024 * 1024), 3),
        "pytorch_bytes": bundle.artifact_bytes,
        "onnxruntime_available": False,
    }

    try:
        import onnxruntime as ort
    except ImportError:
        report["note"] = "onnxruntime not installed in current Python environment; parity benchmark skipped."
        REPORTS_DIR.mkdir(parents=True, exist_ok=True)
        (REPORTS_DIR / "onnx_benchmark_report.json").write_text(json.dumps(report, indent=2), encoding="utf-8")
        return report

    sess = ort.InferenceSession(str(out_onnx), providers=["CPUExecutionProvider"])
    rng = np.random.default_rng(42)
    test_np = rng.standard_normal((4, 3, 224, 224)).astype(np.float32)
    test_t = torch.from_numpy(test_np)

    with torch.inference_mode():
        pt_leaf, pt_dis, pt_feat = bundle.model(test_t)
    ort_leaf, ort_dis, ort_feat = sess.run(None, {"image": test_np})

    max_diff_leaf = float(np.max(np.abs(pt_leaf.numpy() - ort_leaf)))
    max_diff_dis = float(np.max(np.abs(pt_dis.numpy() - ort_dis)))
    max_diff_feat = float(np.max(np.abs(pt_feat.numpy() - ort_feat)))

    # Latency comparison (batch=1)
    single_np = test_np[:1]
    single_t = test_t[:1]
    for _ in range(5):
        with torch.inference_mode():
            bundle.model(single_t)
        sess.run(None, {"image": single_np})

    pt_ms, ort_ms = [], []
    for _ in range(runs):
        t0 = time.perf_counter()
        with torch.inference_mode():
            bundle.model(single_t)
        pt_ms.append((time.perf_counter() - t0) * 1000.0)

        t1 = time.perf_counter()
        sess.run(None, {"image": single_np})
        ort_ms.append((time.perf_counter() - t1) * 1000.0)

    report.update(
        {
            "onnxruntime_available": True,
            "max_abs_diff_leaf_logit": round(max_diff_leaf, 6),
            "max_abs_diff_disease_logits": round(max_diff_dis, 6),
            "max_abs_diff_features": round(max_diff_feat, 6),
            "parity_passed": max(max_diff_leaf, max_diff_dis) < 1e-4,
            "pytorch_p50_ms": round(float(np.percentile(pt_ms, 50)), 2),
            "pytorch_p95_ms": round(float(np.percentile(pt_ms, 95)), 2),
            "onnx_p50_ms": round(float(np.percentile(ort_ms, 50)), 2),
            "onnx_p95_ms": round(float(np.percentile(ort_ms, 95)), 2),
        }
    )
    REPORTS_DIR.mkdir(parents=True, exist_ok=True)
    (REPORTS_DIR / "onnx_benchmark_report.json").write_text(json.dumps(report, indent=2), encoding="utf-8")
    return report


def main() -> None:
    parser = argparse.ArgumentParser(description="Export LeafGuard AI to ONNX and benchmark parity.")
    parser.add_argument("--runs", type=int, default=40)
    args = parser.parse_args()
    print(json.dumps(export_and_benchmark_onnx(runs=args.runs), indent=2))


if __name__ == "__main__":
    main()
