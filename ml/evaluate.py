"""Independent evaluation on untouched controlled, field, and OOD test splits."""

from __future__ import annotations

import argparse
import json
import math
import time
from collections import Counter
from pathlib import Path
from typing import Any

import numpy as np
import torch
from PIL import Image
from sklearn.metrics import classification_report, confusion_matrix, f1_score

from ml.model import ROOT_DIR, load_inference_bundle, predict_pil_image
from ml.train import load_manifest_rows

REPORTS_DIR = ROOT_DIR / "reports"


def wilson_ci(successes: int, total: int, z: float = 1.96) -> tuple[float, float]:
    """95% Wilson score confidence interval for a binomial proportion."""
    if total == 0:
        return (0.0, 0.0)
    p = successes / total
    denom = 1.0 + (z * z) / total
    center = (p + (z * z) / (2.0 * total)) / denom
    half = (z * math.sqrt((p * (1.0 - p) + (z * z) / (4.0 * total)) / total)) / denom
    return (round(max(0.0, center - half), 4), round(min(1.0, center + half), 4))


def evaluate_leaf_gate(rows: list[dict[str, str]], preds: list[dict[str, Any]]) -> dict[str, Any]:
    """Compute full 3-way leaf screening metrics including abstention and hard-negative rejection."""
    true_labels = [int(r["leaf_label"]) for r in rows]
    is_hard = [r.get("is_hard_negative", "False") == "True" for r in rows]

    # 3-way counts: true_pos vs true_neg -> LEAF_DETECTED, UNCERTAIN, NON_LEAF
    cm_3way = {
        "true_leaf": Counter(),
        "true_non_leaf": Counter(),
        "hard_negative": Counter(),
    }
    for y, h, p in zip(true_labels, is_hard, preds):
        st = p["status"]
        if y == 1:
            cm_3way["true_leaf"][st] += 1
        else:
            cm_3way["true_non_leaf"][st] += 1
            if h:
                cm_3way["hard_negative"][st] += 1

    n_pos = sum(1 for y in true_labels if y == 1)
    n_neg = sum(1 for y in true_labels if y == 0)
    n_hard = sum(1 for y, h in zip(true_labels, is_hard) if y == 0 and h)

    tp = cm_3way["true_leaf"]["LEAF_DETECTED"]
    fn_rej = cm_3way["true_leaf"]["NON_LEAF"]
    pos_abs = cm_3way["true_leaf"]["UNCERTAIN"]

    tn_strict = cm_3way["true_non_leaf"]["NON_LEAF"]
    fp_accept = cm_3way["true_non_leaf"]["LEAF_DETECTED"]
    neg_abs = cm_3way["true_non_leaf"]["UNCERTAIN"]

    hard_tn = cm_3way["hard_negative"]["NON_LEAF"]
    hard_fp = cm_3way["hard_negative"]["LEAF_DETECTED"]

    # Binary metrics treating UNCERTAIN as non-accepted (conservative)
    recall = tp / max(1, n_pos)
    precision = tp / max(1, tp + fp_accept)
    specificity_strict = tn_strict / max(1, n_neg)
    f1 = (2 * precision * recall) / max(1e-9, precision + recall)
    balanced_acc = 0.5 * (recall + specificity_strict)
    strict_acc = (tp + tn_strict) / max(1, len(rows))

    # Selective accuracy on non-abstained samples
    non_abs_total = (n_pos - pos_abs) + (n_neg - neg_abs)
    selective_acc = (tp + tn_strict) / max(1, non_abs_total)
    coverage = non_abs_total / max(1, len(rows))

    return {
        "total_samples": len(rows),
        "actual_leaves": n_pos,
        "actual_non_leaves": n_neg,
        "actual_hard_negatives": n_hard,
        "confusion_3way": {k: dict(v) for k, v in cm_3way.items()},
        "leaf_acceptance_recall": round(recall, 4),
        "leaf_acceptance_recall_wilson95": wilson_ci(tp, n_pos),
        "leaf_precision": round(precision, 4),
        "strict_negative_rejection": round(specificity_strict, 4),
        "strict_negative_rejection_wilson95": wilson_ci(tn_strict, n_neg),
        "false_acceptance_rate": round(fp_accept / max(1, n_neg), 4),
        "hard_negative_strict_rejection": round(hard_tn / max(1, n_hard), 4) if n_hard else None,
        "hard_negative_rejection_wilson95": wilson_ci(hard_tn, n_hard) if n_hard else None,
        "hard_negative_false_acceptance": round(hard_fp / max(1, n_hard), 4) if n_hard else None,
        "leaf_f1": round(f1, 4),
        "balanced_accuracy": round(balanced_acc, 4),
        "strict_accuracy_over_all": round(strict_acc, 4),
        "coverage": round(coverage, 4),
        "selective_accuracy": round(selective_acc, 4),
        "abstention_rate_leaves": round(pos_abs / max(1, n_pos), 4),
        "abstention_rate_negatives": round(neg_abs / max(1, n_neg), 4),
    }


def evaluate_disease_head(
    rows: list[dict[str, str]],
    preds: list[dict[str, Any]],
    class_names: list[str],
) -> dict[str, Any]:
    """Evaluate supported disease classification end-to-end and selectively."""
    sup_pairs = [
        (r, p)
        for r, p in zip(rows, preds)
        if r.get("disease_label", "") not in ("", "None", "null", None)
    ]
    if not sup_pairs:
        return {"total_supported_samples": 0}

    label_to_id = {name: i for i, name in enumerate(class_names)}
    y_true_all: list[int] = []
    y_pred_sel: list[int] = []
    y_true_sel: list[int] = []
    e2e_correct = 0
    gate_failures = 0
    diag_uncertain_or_unsupported = 0

    for r, p in sup_pairs:
        true_id = int(r["disease_label"])
        y_true_all.append(true_id)
        if p["status"] != "LEAF_DETECTED":
            gate_failures += 1
            continue
        if p["diagnosis_status"] != "SUPPORTED" or p.get("canonical_label") not in label_to_id:
            diag_uncertain_or_unsupported += 1
            continue
        pred_id = label_to_id[p["canonical_label"]]
        y_true_sel.append(true_id)
        y_pred_sel.append(pred_id)
        if pred_id == true_id:
            e2e_correct += 1

    n_total = len(sup_pairs)
    n_sel = len(y_true_sel)
    coverage = n_sel / max(1, n_total)
    e2e_acc = e2e_correct / max(1, n_total)
    sel_acc = e2e_correct / max(1, n_sel) if n_sel else 0.0

    per_class: dict[str, Any] = {}
    cm: list[list[int]] = []
    macro_f1 = 0.0
    weighted_f1 = 0.0
    if n_sel > 0:
        labels_idx = list(range(len(class_names)))
        rep = classification_report(
            y_true_sel,
            y_pred_sel,
            labels=labels_idx,
            target_names=class_names,
            output_dict=True,
            zero_division=0,
        )
        for cname in class_names:
            per_class[cname] = {
                "precision": round(rep[cname]["precision"], 4),
                "recall": round(rep[cname]["recall"], 4),
                "f1": round(rep[cname]["f1-score"], 4),
                "support": int(rep[cname]["support"]),
            }
        macro_f1 = float(f1_score(y_true_sel, y_pred_sel, average="macro", zero_division=0))
        weighted_f1 = float(f1_score(y_true_sel, y_pred_sel, average="weighted", zero_division=0))
        cm = confusion_matrix(y_true_sel, y_pred_sel, labels=labels_idx).tolist()

    return {
        "total_supported_samples": n_total,
        "diagnosed_supported_count": n_sel,
        "upstream_leaf_gate_failures": gate_failures,
        "disease_gate_uncertain_or_unsupported": diag_uncertain_or_unsupported,
        "coverage": round(coverage, 4),
        "end_to_end_correct": e2e_correct,
        "end_to_end_accuracy": round(e2e_acc, 4),
        "selective_accuracy": round(sel_acc, 4),
        "macro_f1": round(macro_f1, 4),
        "weighted_f1": round(weighted_f1, 4),
        "per_class": per_class,
        "confusion_matrix_labels": class_names,
        "confusion_matrix": cm,
    }


def benchmark_latency(bundle: Any, sample_paths: list[Path], device: str = "cpu", runs: int = 50) -> dict[str, Any]:
    """Measure warmed end-to-end inference latency (PIL decode + transform + forward)."""
    if not sample_paths:
        return {}
    # Warmup
    with Image.open(sample_paths[0]) as im:
        rgb = im.convert("RGB")
        for _ in range(5):
            predict_pil_image(bundle, rgb, device=device)

    latencies_ms: list[float] = []
    for i in range(runs):
        p = sample_paths[i % len(sample_paths)]
        t0 = time.perf_counter()
        with Image.open(p) as im:
            rgb = im.convert("RGB")
            predict_pil_image(bundle, rgb, device=device)
        latencies_ms.append((time.perf_counter() - t0) * 1000.0)

    arr = np.array(latencies_ms)
    return {
        "device": device,
        "runs": runs,
        "p50_ms": round(float(np.percentile(arr, 50)), 2),
        "p95_ms": round(float(np.percentile(arr, 95)), 2),
        "mean_ms": round(float(arr.mean()), 2),
    }


def run_evaluation(device: str = "cpu") -> dict[str, Any]:
    """Run full untouched evaluation across test_controlled, test_field, and test_ood."""
    bundle = load_inference_bundle(device=device)
    rows = load_manifest_rows()
    class_names = [c["canonical_label"] for c in bundle.labels["disease_classes"]]

    def predict_rows(sub_rows: list[dict[str, str]]) -> list[dict[str, Any]]:
        out = []
        for r in sub_rows:
            p = Path(r["path"])
            if not p.is_absolute():
                p = ROOT_DIR / p
            with Image.open(p) as im:
                out.append(predict_pil_image(bundle, im.convert("RGB"), device=device))
        return out

    ctrl_rows = [r for r in rows if r["split"] == "test_controlled"]
    field_rows = [r for r in rows if r["split"] == "test_field"]
    ood_rows = [r for r in rows if r["split"] == "test_ood"]

    ctrl_preds = predict_rows(ctrl_rows)
    field_preds = predict_rows(field_rows)
    ood_preds = predict_rows(ood_rows)

    ctrl_leaf = evaluate_leaf_gate(ctrl_rows, ctrl_preds)
    ctrl_dis = evaluate_disease_head(ctrl_rows, ctrl_preds, class_names)

    field_leaf = evaluate_leaf_gate(field_rows, field_preds) if field_rows else {}
    field_dis = evaluate_disease_head(field_rows, field_preds, class_names) if field_rows else {}

    # OOD evaluation
    ood_leaf_accepted = sum(1 for p in ood_preds if p["status"] == "LEAF_DETECTED")
    ood_false_diag = sum(1 for p in ood_preds if p["diagnosis_status"] == "SUPPORTED")
    ood_metrics = {
        "total_ood_leaves": len(ood_rows),
        "leaf_acceptance_recall": round(ood_leaf_accepted / max(1, len(ood_rows)), 4),
        "unknown_species_false_diagnosis_rate": round(ood_false_diag / max(1, len(ood_rows)), 4),
        "unknown_species_rejected_or_uncertain_rate": round(
            1.0 - (ood_false_diag / max(1, len(ood_rows))), 4
        ),
    }

    # Collect up to 10 failure examples
    failures: list[dict[str, Any]] = []
    for split_name, s_rows, s_preds in [
        ("test_controlled", ctrl_rows, ctrl_preds),
        ("test_field", field_rows, field_preds),
    ]:
        for r, p in zip(s_rows, s_preds):
            if len(failures) >= 10:
                break
            y_leaf = int(r["leaf_label"])
            if y_leaf == 0 and p["status"] == "LEAF_DETECTED":
                failures.append({"split": split_name, "type": "false_acceptance", "path": r["path"], "source": r["source"], "leaf_score": p["leaf_score"]})
            elif y_leaf == 1 and p["status"] == "NON_LEAF":
                failures.append({"split": split_name, "type": "false_rejection", "path": r["path"], "source": r["source"], "leaf_score": p["leaf_score"]})
            elif r.get("disease_label", "") not in ("", "None", "null", None) and p["diagnosis_status"] == "SUPPORTED" and p.get("canonical_label") != r["canonical_label"]:
                failures.append({"split": split_name, "type": "disease_misclassification", "path": r["path"], "true": r["canonical_label"], "pred": p.get("canonical_label"), "score": p.get("disease_score")})

    sample_paths = [ROOT_DIR / r["path"] for r in ctrl_rows[:20]]
    latency_cpu = benchmark_latency(bundle, sample_paths, device="cpu", runs=40)

    report = {
        "model_version": bundle.config["model_version"],
        "artifact_bytes": bundle.artifact_bytes,
        "artifact_mb": round(bundle.artifact_bytes / (1024 * 1024), 3),
        "artifact_sha256": bundle.artifact_sha256,
        "thresholds": bundle.thresholds,
        "controlled_test": {
            "leaf_screening": ctrl_leaf,
            "disease_classification": ctrl_dis,
        },
        "field_test_plantdoc": {
            "leaf_screening": field_leaf,
            "disease_classification": field_dis,
        },
        "ood_test": ood_metrics,
        "latency_cpu": latency_cpu,
        "failure_examples": failures,
    }

    REPORTS_DIR.mkdir(parents=True, exist_ok=True)
    (REPORTS_DIR / "evaluation_report.json").write_text(json.dumps(report, indent=2), encoding="utf-8")

    md = [
        "# LeafGuard AI — Independent Evaluation Report",
        "",
        f"- **Model Version:** `{report['model_version']}`",
        f"- **Artifact Size:** {report['artifact_mb']} MB ({report['artifact_bytes']} bytes)",
        f"- **Artifact SHA-256:** `{report['artifact_sha256']}`",
        f"- **CPU Latency:** p50={latency_cpu.get('p50_ms')} ms, p95={latency_cpu.get('p95_ms')} ms",
        "",
        "## Controlled Test (`test_controlled`)",
        f"- Samples: {ctrl_leaf['total_samples']} (Leaves: {ctrl_leaf['actual_leaves']}, Negatives: {ctrl_leaf['actual_non_leaves']}, Hard Negatives: {ctrl_leaf['actual_hard_negatives']})",
        f"- Leaf Acceptance Recall: {ctrl_leaf['leaf_acceptance_recall']} (95% Wilson CI: {ctrl_leaf['leaf_acceptance_recall_wilson95']})",
        f"- Strict Negative Rejection: {ctrl_leaf['strict_negative_rejection']} (95% Wilson CI: {ctrl_leaf['strict_negative_rejection_wilson95']})",
        f"- Hard Negative Rejection: {ctrl_leaf['hard_negative_strict_rejection']} (95% Wilson CI: {ctrl_leaf['hard_negative_rejection_wilson95']})",
        f"- False Acceptance Rate: {ctrl_leaf['false_acceptance_rate']}",
        f"- Disease Macro-F1 (selective): {ctrl_dis.get('macro_f1')} | End-to-End Accuracy: {ctrl_dis.get('end_to_end_accuracy')} | Coverage: {ctrl_dis.get('coverage')}",
        "",
        "## Field Test (`test_field` — PlantDoc Official Test)",
        f"- Samples: {field_leaf.get('total_samples', 0)}",
        f"- Leaf Acceptance Recall: {field_leaf.get('leaf_acceptance_recall')}",
        f"- Disease Macro-F1 (selective): {field_dis.get('macro_f1')} | End-to-End Accuracy: {field_dis.get('end_to_end_accuracy')} | Coverage: {field_dis.get('coverage')}",
        "",
        "## OOD Unseen Crops (`test_ood`)",
        f"- Samples: {ood_metrics['total_ood_leaves']}",
        f"- Leaf Acceptance Recall: {ood_metrics['leaf_acceptance_recall']}",
        f"- Unknown Species False Diagnosis Rate: {ood_metrics['unknown_species_false_diagnosis_rate']}",
    ]
    (REPORTS_DIR / "evaluation_report.md").write_text("\n".join(md) + "\n", encoding="utf-8")
    print("[DONE] Evaluation report written to reports/evaluation_report.json and .md")
    return report


def main() -> None:
    parser = argparse.ArgumentParser(description="Evaluate LeafGuard AI on untouched test splits.")
    parser.add_argument("--device", type=str, default="cpu")
    args = parser.parse_args()
    run_evaluation(device=args.device)


if __name__ == "__main__":
    main()
