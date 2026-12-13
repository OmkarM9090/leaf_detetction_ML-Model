"""Cloud/local candidate model benchmarking (MobileNetV3-Small, MobileNetV3-Large, EfficientNet-B0)."""

from __future__ import annotations

import argparse
import json
import time
from pathlib import Path
from typing import Any

import torch
import torch.nn as nn
from torch.utils.data import DataLoader
from torchvision.models import (
    EfficientNet_B0_Weights,
    MobileNet_V3_Large_Weights,
    MobileNet_V3_Small_Weights,
    efficientnet_b0,
    mobilenet_v3_large,
    mobilenet_v3_small,
)

from ml.model import ROOT_DIR, build_eval_transform, build_train_transform, load_model_config
from ml.train import (
    LeafGuardDataset,
    compute_disease_class_weights,
    evaluate_split,
    load_manifest_rows,
    set_seed,
    train_epoch,
)

REPORTS_DIR = ROOT_DIR / "reports"


class CandidateDualHead(nn.Module):
    """Unified dual-head wrapper for compact torchvision backbones."""

    def __init__(self, arch: str, num_classes: int, hidden_dim: int = 192, dropout: float = 0.2) -> None:
        super().__init__()
        if arch == "mobilenet_v3_small":
            base = mobilenet_v3_small(weights=MobileNet_V3_Small_Weights.DEFAULT)
            feat_dim = 576
        elif arch == "mobilenet_v3_large":
            base = mobilenet_v3_large(weights=MobileNet_V3_Large_Weights.DEFAULT)
            feat_dim = 960
        elif arch == "efficientnet_b0":
            base = efficientnet_b0(weights=EfficientNet_B0_Weights.DEFAULT)
            feat_dim = 1280
        else:
            raise ValueError(f"Unsupported candidate architecture: {arch}")

        self.features = base.features
        self.avgpool = base.avgpool
        self.feature_dim = feat_dim
        self.leaf_head = nn.Sequential(
            nn.Linear(feat_dim, hidden_dim),
            nn.Hardswish(),
            nn.Dropout(p=dropout),
            nn.Linear(hidden_dim, 1),
        )
        self.disease_head = nn.Sequential(
            nn.Linear(feat_dim, hidden_dim),
            nn.Hardswish(),
            nn.Dropout(p=dropout),
            nn.Linear(hidden_dim, num_classes),
        )
        self._frozen_backbone = True
        for p in self.features.parameters():
            p.requires_grad = False
        self.features.eval()

    def train(self, mode: bool = True) -> "CandidateDualHead":
        super().train(mode)
        if mode and self._frozen_backbone:
            self.features.eval()
        return self

    def forward(self, x: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
        x = self.features(x)
        x = self.avgpool(x)
        feats = torch.flatten(x, 1)
        return self.leaf_head(feats), self.disease_head(feats), feats


def benchmark_candidates(
    arches: list[str],
    epochs: int = 3,
    batch_size: int = 16,
    seed: int = 42,
) -> dict[str, Any]:
    """Benchmark candidate architectures on identical train/val splits with peak memory and step timing."""
    set_seed(seed)
    cfg = load_model_config()
    num_classes = cfg["num_disease_classes"]
    device = "cuda" if torch.cuda.is_available() else "cpu"
    use_amp = device == "cuda"

    rows = load_manifest_rows()
    train_rows = [r for r in rows if r["split"] == "train"]
    val_rows = [r for r in rows if r["split"] == "val"]
    train_loader = DataLoader(LeafGuardDataset(train_rows, build_train_transform(cfg)), batch_size=batch_size, shuffle=True)
    val_loader = DataLoader(LeafGuardDataset(val_rows, build_eval_transform(cfg)), batch_size=batch_size, shuffle=False)

    class_weights = compute_disease_class_weights(train_rows, num_classes).to(device)
    leaf_crit = nn.BCEWithLogitsLoss()
    dis_crit = nn.CrossEntropyLoss(weight=class_weights, ignore_index=-1)
    scaler = torch.amp.GradScaler("cuda", enabled=use_amp) if use_amp else None

    results: dict[str, Any] = {"device": device, "batch_size": batch_size, "epochs": epochs, "candidates": {}}
    for arch in arches:
        if device == "cuda":
            torch.cuda.reset_peak_memory_stats()
        model = CandidateDualHead(arch, num_classes=num_classes, hidden_dim=cfg["hidden_dim"], dropout=cfg["dropout"]).to(device)
        opt = torch.optim.AdamW([p for p in model.parameters() if p.requires_grad], lr=1e-3, weight_decay=1e-4)
        t0 = time.perf_counter()
        best_val: dict[str, float] = {}
        for _ in range(1, epochs + 1):
            train_epoch(model, train_loader, opt, leaf_crit, dis_crit, device, use_amp, scaler)
            va = evaluate_split(model, val_loader, device)
            if va["composite_score"] > best_val.get("composite_score", -1.0):
                best_val = va
        elapsed = round(time.perf_counter() - t0, 2)
        peak_vram_mb = round(torch.cuda.max_memory_allocated() / (1024**2), 2) if device == "cuda" else 0.0
        param_count = sum(p.numel() for p in model.parameters())
        results["candidates"][arch] = {
            "params": param_count,
            "elapsed_seconds": elapsed,
            "peak_vram_mb": peak_vram_mb,
            "best_val": best_val,
        }

    REPORTS_DIR.mkdir(parents=True, exist_ok=True)
    (REPORTS_DIR / "candidate_benchmark_report.json").write_text(json.dumps(results, indent=2), encoding="utf-8")
    return results


def main() -> None:
    parser = argparse.ArgumentParser(description="Benchmark candidate backbones on identical splits.")
    parser.add_argument("--arches", nargs="+", default=["mobilenet_v3_small", "mobilenet_v3_large", "efficientnet_b0"])
    parser.add_argument("--epochs", type=int, default=3)
    parser.add_argument("--batch-size", type=int, default=16)
    parser.add_argument("--seed", type=int, default=42)
    args = parser.parse_args()
    out = benchmark_candidates(args.arches, epochs=args.epochs, batch_size=args.batch_size, seed=args.seed)
    print(json.dumps(out, indent=2))


if __name__ == "__main__":
    main()
