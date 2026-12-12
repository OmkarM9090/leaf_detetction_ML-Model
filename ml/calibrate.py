"""Calibrate leaf acceptance/rejection thresholds, disease temperature scaling, and OOD gates."""

from __future__ import annotations

import argparse
import json
from pathlib import Path
from typing import Any

import numpy as np
import torch
from scipy.optimize import minimize_scalar
from torch.utils.data import DataLoader

from ml.model import (
    CONFIGS_DIR,
    ROOT_DIR,
    load_inference_bundle,
)
from ml.train import LeafGuardDataset, load_manifest_rows

REPORTS_DIR = ROOT_DIR / "reports"


@torch.inference_mode()
def collect_outputs(bundle: Any, rows: list[dict[str, str]], device: str, batch_size: int = 32) -> dict[str, Any]:
    """Run model on a list of manifest rows and collect raw logits, features, and labels."""
    if not rows:
        return {
            "leaf_scores": np.array([], dtype=np.float32),
            "leaf_labels": np.array([], dtype=np.int64),
            "disease_logits": np.zeros((0, bundle.config["num_disease_classes"]), dtype=np.float32),
            "disease_labels": np.array([], dtype=np.int64),
            "ood_distances": np.array([], dtype=np.float32),
        }

    ds = LeafGuardDataset(rows, bundle.transform)
    loader = DataLoader(ds, batch_size=batch_size, shuffle=False, num_workers=0)

    leaf_scores, leaf_labels = [], []
    dis_logits, dis_labels = [], []
    ood_dists = []

    proto_norm = (
        torch.nn.functional.normalize(bundle.prototypes, dim=-1)
        if bundle.prototypes is not None
        else None
    )

    for x, y_leaf, y_dis in loader:
        x = x.to(device)
        l_logit, d_logit, feats = bundle.model(x)
        leaf_scores.append(torch.sigmoid(l_logit.squeeze(-1)).cpu().numpy())
        leaf_labels.append(y_leaf.numpy().astype(np.int64))
        dis_logits.append(d_logit.cpu().numpy())
        dis_labels.append(y_dis.numpy().astype(np.int64))

        if proto_norm is not None:
            fn = torch.nn.functional.normalize(feats, dim=-1)
            cos_sim = torch.matmul(fn, proto_norm.T)
            ood_dists.append((1.0 - cos_sim.max(dim=-1).values).cpu().numpy())

    return {
        "leaf_scores": np.concatenate(leaf_scores),
        "leaf_labels": np.concatenate(leaf_labels),
        "disease_logits": np.concatenate(dis_logits, axis=0),
        "disease_labels": np.concatenate(dis_labels),
        "ood_distances": np.concatenate(ood_dists) if ood_dists else np.array([], dtype=np.float32),
    }


def calibrate_leaf_thresholds(scores: np.ndarray, labels: np.ndarray) -> dict[str, Any]:
    """Select reject_threshold and accept_threshold prioritizing low false acceptance with high recall."""
    pos = labels == 1
    neg = labels == 0
    if not pos.any() or not neg.any():
        return {"reject_threshold": 0.35, "accept_threshold": 0.65, "note": "insufficient_cal_classes"}

    best_cfg = None
    best_obj = -1e9
    for rej in np.linspace(0.25, 0.60, 15):
        for acc in np.linspace(max(rej + 0.10, 0.75), 0.96, 16):
            fa_rate = float((scores[neg] >= acc).mean())
            strict_neg_rej = float((scores[neg] < rej).mean())
            pos_recall = float((scores[pos] >= acc).mean())
            abstain_rate = float(((scores >= rej) & (scores < acc)).mean())

            # Heavily penalize false acceptance; reward recall and strict negative rejection
            obj = (2.0 * pos_recall) + (2.0 * strict_neg_rej) - (8.0 * fa_rate) - (0.5 * abstain_rate)
            if obj > best_obj:
                best_obj = obj
                best_cfg = {
                    "reject_threshold": round(float(rej), 4),
                    "accept_threshold": round(float(acc), 4),
                    "cal_pos_recall": round(pos_recall, 4),
                    "cal_strict_neg_rejection": round(strict_neg_rej, 4),
                    "cal_false_acceptance": round(fa_rate, 4),
                    "cal_abstain_rate": round(abstain_rate, 4),
                }
    return best_cfg or {"reject_threshold": 0.35, "accept_threshold": 0.65}


def fit_temperature(logits: np.ndarray, labels: np.ndarray) -> float:
    """Fit scalar temperature T > 0 on calibration disease logits by minimizing NLL."""
    if len(labels) < 10:
        return 1.0
    logits_t = torch.from_numpy(logits).float()
    labels_t = torch.from_numpy(labels).long()
    ce = torch.nn.CrossEntropyLoss()

    def nll(temp: float) -> float:
        with torch.no_grad():
            return float(ce(logits_t / max(temp, 1e-3), labels_t).item())

    res = minimize_scalar(nll, bounds=(0.25, 5.0), method="bounded")
    return round(float(res.x), 4)


def run_calibration(batch_size: int = 32) -> dict[str, Any]:
    """Calibrate leaf and disease gates on cal + cal_ood splits and write configs/thresholds.json."""
    device = "cuda" if torch.cuda.is_available() else "cpu"
    bundle = load_inference_bundle(device=device)
    rows = load_manifest_rows()
    cal_rows = [r for r in rows if r["split"] == "cal"]
    cal_ood_rows = [r for r in rows if r["split"] == "cal_ood"]

    if not cal_rows:
        raise RuntimeError("No 'cal' split rows found in manifest.")

    cal_out = collect_outputs(bundle, cal_rows, device=device, batch_size=batch_size)
    leaf_cal = calibrate_leaf_thresholds(cal_out["leaf_scores"], cal_out["leaf_labels"])

    # Disease temperature scaling on supported calibration leaves
    dis_mask = cal_out["disease_labels"] >= 0
    sup_logits = cal_out["disease_logits"][dis_mask]
    sup_labels = cal_out["disease_labels"][dis_mask]
    temperature = fit_temperature(sup_logits, sup_labels)

    # Calibrated probabilities & margins on supported cal samples
    if len(sup_logits) > 0:
        probs = torch.softmax(torch.from_numpy(sup_logits) / temperature, dim=-1).numpy()
        sorted_p = np.sort(probs, axis=-1)
        top1_p = sorted_p[:, -1]
        margins = sorted_p[:, -1] - sorted_p[:, -2]
        min_conf = round(float(np.clip(np.quantile(top1_p, 0.05), 0.40, 0.75)), 4)
        min_margin = round(float(np.clip(np.quantile(margins, 0.05), 0.08, 0.35)), 4)
    else:
        min_conf = 0.55
        min_margin = 0.15

    # OOD prototype distance threshold using cal supported vs cal_ood unseen crops
    max_ood_dist: float | None = None
    ood_stats: dict[str, Any] = {}
    if len(cal_out["ood_distances"]) > 0 and dis_mask.any():
        sup_ood = cal_out["ood_distances"][dis_mask]
        ood_out = collect_outputs(bundle, cal_ood_rows, device=device, batch_size=batch_size)
        if len(ood_out["ood_distances"]) > 0:
            unseen_ood = ood_out["ood_distances"]
            cand = float(np.quantile(sup_ood, 0.98))
            best_t = cand
            best_score = -1.0
            lo = float(min(sup_ood.min(), unseen_ood.min()))
            hi = float(max(sup_ood.max(), unseen_ood.max()))
            for t in np.linspace(lo, hi, 40):
                sup_keep = float((sup_ood <= t).mean())
                ood_rej = float((unseen_ood > t).mean())
                sc = sup_keep + ood_rej
                if sup_keep >= 0.92 and sc > best_score:
                    best_score = sc
                    best_t = float(t)
            max_ood_dist = round(max(0.30, best_t), 4)
            ood_stats = {
                "cal_supported_keep_rate": round(float((sup_ood <= max_ood_dist).mean()), 4),
                "cal_ood_rejection_rate": round(float((unseen_ood > max_ood_dist).mean()), 4),
                "cal_ood_count": int(len(unseen_ood)),
            }
        else:
            # All classes supported; use 99th percentile of supported calibration distances (floored at 0.35)
            max_ood_dist = round(max(0.35, float(np.quantile(sup_ood, 0.99))), 4)
            ood_stats = {
                "cal_supported_keep_rate": round(float((sup_ood <= max_ood_dist).mean()), 4),
                "cal_ood_count": 0,
            }

    thresholds = {
        "version": "1.0.0",
        "calibrated": True,
        "calibration_samples": len(cal_rows),
        "calibration_ood_samples": len(cal_ood_rows),
        "leaf_gate": {
            "reject_threshold": leaf_cal["reject_threshold"],
            "accept_threshold": leaf_cal["accept_threshold"],
        },
        "disease_gate": {
            "temperature": temperature,
            "min_confidence": min_conf,
            "min_margin": min_margin,
            "max_ood_distance": max_ood_dist,
        },
    }
    (CONFIGS_DIR / "thresholds.json").write_text(json.dumps(thresholds, indent=2), encoding="utf-8")

    report = {
        "thresholds": thresholds,
        "leaf_calibration_metrics": leaf_cal,
        "ood_calibration_metrics": ood_stats,
    }
    REPORTS_DIR.mkdir(parents=True, exist_ok=True)
    (REPORTS_DIR / "calibration_report.json").write_text(json.dumps(report, indent=2), encoding="utf-8")
    print(f"[DONE] Calibrated thresholds saved: {thresholds}")
    return report


def main() -> None:
    parser = argparse.ArgumentParser(description="Calibrate LeafGuard AI decision thresholds.")
    parser.add_argument("--batch-size", type=int, default=32)
    args = parser.parse_args()
    run_calibration(batch_size=args.batch_size)


if __name__ == "__main__":
    main()
