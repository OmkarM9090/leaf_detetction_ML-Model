"""Transfer learning and validation-driven partial fine-tuning for LeafGuard AI."""

from __future__ import annotations

import argparse
import csv
import json
import random
import time
from collections import Counter
from pathlib import Path
from typing import Any

import numpy as np
import torch
import torch.nn as nn
from PIL import Image
from sklearn.metrics import f1_score, precision_score, recall_score
from torch.utils.data import DataLoader, Dataset

from ml.model import (
    ARTIFACTS_DIR,
    ROOT_DIR,
    LeafGuardModel,
    build_eval_transform,
    build_train_transform,
    load_labels_config,
    load_model_config,
    save_inference_artifact,
)

MANIFEST_PATH = ROOT_DIR / "data" / "manifests" / "manifest.csv"
CHECKPOINTS_DIR = ROOT_DIR / "checkpoints"
REPORTS_DIR = ROOT_DIR / "reports"


def set_seed(seed: int) -> None:
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(seed)


def load_manifest_rows(manifest_path: Path = MANIFEST_PATH) -> list[dict[str, str]]:
    if not manifest_path.exists():
        raise FileNotFoundError(f"Manifest not found at {manifest_path}. Run ml/prepare_data.py first.")
    with manifest_path.open("r", encoding="utf-8") as f:
        return list(csv.DictReader(f))


class LeafGuardDataset(Dataset):
    """Dataset reading cleaned RGB images from manifest rows."""

    def __init__(self, rows: list[dict[str, str]], transform: Any) -> None:
        self.rows = rows
        self.transform = transform

    def __len__(self) -> int:
        return len(self.rows)

    def __getitem__(self, idx: int) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
        row = self.rows[idx]
        img_path = Path(row["path"])
        if not img_path.is_absolute():
            img_path = ROOT_DIR / img_path
        with Image.open(img_path) as im:
            rgb = im.convert("RGB")
            tensor = self.transform(rgb)
        leaf_label = torch.tensor(float(row["leaf_label"]), dtype=torch.float32)
        dis_raw = row.get("disease_label", "")
        dis_label = int(dis_raw) if dis_raw not in ("", "None", "null", None) else -1
        return tensor, leaf_label, torch.tensor(dis_label, dtype=torch.long)


def compute_disease_class_weights(rows: list[dict[str, str]], num_classes: int) -> torch.Tensor:
    """Compute smoothed inverse-frequency weights from training split only."""
    counts = Counter()
    for r in rows:
        dis = r.get("disease_label", "")
        if dis not in ("", "None", "null", None):
            counts[int(dis)] += 1
    weights = []
    max_cnt = max(counts.values()) if counts else 1
    for c in range(num_classes):
        cnt = counts.get(c, 0)
        weights.append((max_cnt / max(1, cnt)) ** 0.5)
    t = torch.tensor(weights, dtype=torch.float32)
    return t / t.mean()


@torch.inference_mode()
def evaluate_split(
    model: LeafGuardModel,
    loader: DataLoader,
    device: str,
    prep_fn: Any = None,
) -> dict[str, float]:
    """Evaluate leaf precision/recall/F1 and masked disease macro-F1 on a DataLoader."""
    model.eval()
    leaf_true: list[int] = []
    leaf_pred: list[int] = []
    dis_true: list[int] = []
    dis_pred: list[int] = []

    for x, y_leaf, y_dis in loader:
        x = prep_fn(x, False) if prep_fn is not None else x.to(device, non_blocking=True)
        leaf_logit, dis_logits, _ = model(x)
        probs = torch.sigmoid(leaf_logit.squeeze(-1)).cpu().numpy()
        preds_leaf = (probs >= 0.5).astype(int).tolist()
        leaf_true.extend(y_leaf.numpy().astype(int).tolist())
        leaf_pred.extend(preds_leaf)

        mask = y_dis >= 0
        if mask.any():
            d_preds = dis_logits[mask].argmax(dim=-1).cpu().numpy().tolist()
            dis_true.extend(y_dis[mask].numpy().tolist())
            dis_pred.extend(d_preds)

    leaf_prec = float(precision_score(leaf_true, leaf_pred, zero_division=0))
    leaf_rec = float(recall_score(leaf_true, leaf_pred, zero_division=0))
    leaf_f1 = float(f1_score(leaf_true, leaf_pred, zero_division=0))
    dis_macro_f1 = float(f1_score(dis_true, dis_pred, average="macro", zero_division=0)) if dis_true else 0.0
    dis_acc = float(np.mean(np.array(dis_true) == np.array(dis_pred))) if dis_true else 0.0
    score = 0.5 * leaf_f1 + 0.5 * dis_macro_f1
    return {
        "leaf_precision": round(leaf_prec, 4),
        "leaf_recall": round(leaf_rec, 4),
        "leaf_f1": round(leaf_f1, 4),
        "disease_macro_f1": round(dis_macro_f1, 4),
        "disease_accuracy": round(dis_acc, 4),
        "composite_score": round(score, 4),
    }


def train_epoch(
    model: LeafGuardModel,
    loader: DataLoader,
    optimizer: torch.optim.Optimizer,
    leaf_criterion: nn.Module,
    disease_criterion: nn.Module,
    device: str,
    use_amp: bool,
    scaler: torch.amp.GradScaler | None,
    prep_fn: Any = None,
) -> dict[str, float]:
    """Run one training epoch with masked disease loss."""
    model.train()
    total_loss = 0.0
    total_leaf_loss = 0.0
    total_dis_loss = 0.0
    steps = 0

    for x, y_leaf, y_dis in loader:
        x = prep_fn(x, True) if prep_fn is not None else x.to(device, non_blocking=True)
        y_leaf = y_leaf.to(device, non_blocking=True)
        y_dis = y_dis.to(device, non_blocking=True)

        optimizer.zero_grad(set_to_none=True)
        with torch.amp.autocast(device_type="cuda", enabled=use_amp):
            leaf_logit, dis_logits, _ = model(x)
            l_loss = leaf_criterion(leaf_logit.squeeze(-1), y_leaf)
            if (y_dis >= 0).any():
                d_loss = disease_criterion(dis_logits, y_dis)
            else:
                d_loss = torch.tensor(0.0, device=device)
            loss = l_loss + d_loss

        if scaler is not None and use_amp:
            scaler.scale(loss).backward()
            scaler.step(optimizer)
            scaler.update()
        else:
            loss.backward()
            optimizer.step()

        total_loss += float(loss.item())
        total_leaf_loss += float(l_loss.item())
        total_dis_loss += float(d_loss.item())
        steps += 1

    denom = max(1, steps)
    return {
        "loss": round(total_loss / denom, 4),
        "leaf_loss": round(total_leaf_loss / denom, 4),
        "disease_loss": round(total_dis_loss / denom, 4),
    }


@torch.inference_mode()
def compute_class_prototypes(
    model: LeafGuardModel,
    train_rows: list[dict[str, str]],
    eval_transform: Any,
    num_classes: int,
    device: str,
    batch_size: int = 32,
) -> torch.Tensor:
    """Compute L2-normalized class feature prototypes from clean training disease samples."""
    dis_rows = [r for r in train_rows if r.get("disease_label", "") not in ("", "None", "null", None)]
    ds = LeafGuardDataset(dis_rows, eval_transform)
    loader = DataLoader(ds, batch_size=batch_size, shuffle=False, num_workers=0)
    model.eval()

    sums = torch.zeros((num_classes, model.feature_dim), dtype=torch.float32, device=device)
    counts = torch.zeros(num_classes, dtype=torch.long, device=device)
    for x, _y_leaf, y_dis in loader:
        x = x.to(device)
        y_dis = y_dis.to(device)
        feats = model.forward_features(x)
        feats = torch.nn.functional.normalize(feats, dim=-1)
        for c in range(num_classes):
            mask = y_dis == c
            if mask.any():
                sums[c] += feats[mask].sum(dim=0)
                counts[c] += int(mask.sum().item())

    protos = torch.nn.functional.normalize(sums / counts.clamp(min=1).unsqueeze(-1), dim=-1)
    return protos.cpu()


def run_training(
    head_epochs: int = 8,
    finetune_epochs: int = 5,
    batch_size: int = 16,
    head_lr: float = 1e-3,
    backbone_lr: float = 2e-5,
    finetune_head_lr: float = 1e-4,
    allow_finetune: bool = True,
    preload_max_mb: int = 0,
    resume: bool = False,
    seed: int = 42,
    backbone: str | None = None,
) -> dict[str, Any]:
    """Execute frozen-backbone transfer learning and optional partial fine-tuning."""
    set_seed(seed)
    cfg = load_model_config()
    chosen_backbone = backbone or cfg.get("backbone", "mobilenet_v3_small")
    labels_cfg = load_labels_config()
    num_classes = cfg["num_disease_classes"]

    device = "cuda" if torch.cuda.is_available() else "cpu"
    gpu_name = torch.cuda.get_device_name(0) if device == "cuda" else "CPU"
    use_amp = device == "cuda"
    print(f"[Train] Backbone: {chosen_backbone} | Device: {device} ({gpu_name}), AMP: {use_amp}")

    rows = load_manifest_rows()
    train_rows = [r for r in rows if r["split"] == "train"]
    val_rows = [r for r in rows if r["split"] == "val"]
    if not train_rows or not val_rows:
        raise RuntimeError(f"Insufficient split rows: train={len(train_rows)}, val={len(val_rows)}")

    train_tf = build_train_transform(cfg)
    eval_tf = build_eval_transform(cfg)

    est_preload_mb = (len(train_rows) * 256 * 256 * 3 + len(val_rows) * 224 * 224 * 3) / (1024 * 1024)
    if device == "cuda" and preload_max_mb > 0 and est_preload_mb <= preload_max_mb:
        # Preload uint8 tensors once into RAM to avoid Windows DataLoader worker crashes and disk I/O bottlenecks
        print(f"[Train] Preloading {len(train_rows)} train and {len(val_rows)} val images into RAM...", flush=True)
        mean = torch.tensor(cfg["preprocessing"]["mean"], device=device).view(1, 3, 1, 1)
        std = torch.tensor(cfg["preprocessing"]["std"], device=device).view(1, 3, 1, 1)

        def _preload(sub_rows: list[dict[str, str]], size: int) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
            n = len(sub_rows)
            imgs = torch.empty((n, 3, size, size), dtype=torch.uint8)
            y_l = torch.empty(n, dtype=torch.float32)
            y_d = torch.empty(n, dtype=torch.long)
            for i, r in enumerate(sub_rows):
                p = Path(r["path"])
                if not p.is_absolute():
                    p = ROOT_DIR / p
                with Image.open(p) as im:
                    rgb = im.convert("RGB").resize((size, size), Image.Resampling.BILINEAR)
                    arr = np.asarray(rgb, dtype=np.uint8)
                    imgs[i] = torch.from_numpy(arr).permute(2, 0, 1)
                y_l[i] = float(r["leaf_label"])
                dis_raw = r.get("disease_label", "")
                y_d[i] = int(dis_raw) if dis_raw not in ("", "None", "null", None) else -1
            return imgs, y_l, y_d

        tr_imgs, tr_yl, tr_yd = _preload(train_rows, 256)
        va_imgs, va_yl, va_yd = _preload(val_rows, 224)
        train_loader = DataLoader(
            torch.utils.data.TensorDataset(tr_imgs, tr_yl, tr_yd),
            batch_size=batch_size,
            shuffle=True,
            num_workers=0,
            pin_memory=True,
        )
        val_loader = DataLoader(
            torch.utils.data.TensorDataset(va_imgs, va_yl, va_yd),
            batch_size=batch_size,
            shuffle=False,
            num_workers=0,
            pin_memory=True,
        )

        def _prep_batch(x_u8: torch.Tensor, is_train: bool) -> torch.Tensor:
            x = x_u8.to(device, non_blocking=True).float().div_(255.0)
            if is_train:
                # Random 224x224 crop from 256x256 + flips + light brightness/contrast
                top = torch.randint(0, 33, (1,)).item()
                left = torch.randint(0, 33, (1,)).item()
                x = x[:, :, top : top + 224, left : left + 224]
                if torch.rand(1).item() < 0.5:
                    x = torch.flip(x, dims=[3])
                if torch.rand(1).item() < 0.2:
                    x = torch.flip(x, dims=[2])
                bright = 1.0 + (torch.rand(1, device=device).item() - 0.5) * 0.2
                x = (x * bright).clamp_(0.0, 1.0)
            return (x - mean) / std
    else:
        train_loader = DataLoader(
            LeafGuardDataset(train_rows, train_tf),
            batch_size=batch_size,
            shuffle=True,
            num_workers=0,
            pin_memory=(device == "cuda"),
        )
        val_loader = DataLoader(
            LeafGuardDataset(val_rows, eval_tf),
            batch_size=batch_size,
            shuffle=False,
            num_workers=0,
            pin_memory=(device == "cuda"),
        )

        def _prep_batch(x_f: torch.Tensor, is_train: bool) -> torch.Tensor:
            return x_f.to(device, non_blocking=True)

    model = LeafGuardModel(
        num_disease_classes=num_classes,
        hidden_dim=cfg["hidden_dim"],
        dropout=cfg["dropout"],
        pretrained=True,
        backbone=chosen_backbone,
    ).to(device)
    model.freeze_backbone()

    class_weights = compute_disease_class_weights(train_rows, num_classes).to(device)
    leaf_criterion = nn.BCEWithLogitsLoss()
    disease_criterion = nn.CrossEntropyLoss(weight=class_weights, ignore_index=-1)
    scaler = torch.amp.GradScaler("cuda", enabled=use_amp) if use_amp else None

    CHECKPOINTS_DIR.mkdir(parents=True, exist_ok=True)
    REPORTS_DIR.mkdir(parents=True, exist_ok=True)
    ARTIFACTS_DIR.mkdir(parents=True, exist_ok=True)

    # Phase 1: Frozen backbone
    optimizer = torch.optim.AdamW(
        [p for p in model.parameters() if p.requires_grad],
        lr=head_lr,
        weight_decay=1e-4,
    )
    best_frozen_score = -1.0
    best_frozen_metrics: dict[str, float] = {}
    frozen_history: list[dict[str, Any]] = []
    frozen_ckpt = CHECKPOINTS_DIR / "best_frozen.pt"
    latest_ckpt = CHECKPOINTS_DIR / "latest_resume.pt"
    start_frozen_epoch = 1

    if resume and latest_ckpt.exists():
        ckpt = torch.load(latest_ckpt, map_location=device, weights_only=False)
        if ckpt.get("stage") == "frozen":
            model.load_state_dict(ckpt["model_state"])
            optimizer.load_state_dict(ckpt["optimizer_state"])
            if scaler is not None and ckpt.get("scaler_state"):
                scaler.load_state_dict(ckpt["scaler_state"])
            best_frozen_score = float(ckpt.get("best_score", -1.0))
            start_frozen_epoch = int(ckpt.get("epoch", 0)) + 1
            print(f"[Resume] Resuming frozen stage from epoch {start_frozen_epoch}")

    t0 = time.perf_counter()
    for epoch in range(start_frozen_epoch, head_epochs + 1):
        tr = train_epoch(model, train_loader, optimizer, leaf_criterion, disease_criterion, device, use_amp, scaler, prep_fn=_prep_batch)
        va = evaluate_split(model, val_loader, device, prep_fn=_prep_batch)
        row_log = {"epoch": epoch, "train": tr, "val": va}
        frozen_history.append(row_log)
        print(
            f"[Frozen E{epoch}/{head_epochs}] loss={tr['loss']:.4f} | "
            f"val leaf_f1={va['leaf_f1']:.4f} dis_f1={va['disease_macro_f1']:.4f} comp={va['composite_score']:.4f}"
        )
        if va["composite_score"] > best_frozen_score:
            best_frozen_score = va["composite_score"]
            best_frozen_metrics = va
            save_inference_artifact(model, frozen_ckpt)
        torch.save(
            {
                "stage": "frozen",
                "epoch": epoch,
                "model_state": model.state_dict(),
                "optimizer_state": optimizer.state_dict(),
                "scaler_state": scaler.state_dict() if scaler is not None else None,
                "best_score": best_frozen_score,
            },
            latest_ckpt,
        )

    # Phase 2: Partial fine-tuning (if GPU or explicitly enabled, and epochs > 0)
    best_ft_score = -1.0
    best_ft_metrics: dict[str, float] = {}
    ft_history: list[dict[str, Any]] = []
    ft_ckpt = CHECKPOINTS_DIR / "best_finetuned.pt"
    unfrozen_blocks: list[int] = []
    selected_stage = "frozen_transfer_learning"

    if allow_finetune and finetune_epochs > 0 and device == "cuda":
        st = torch.load(frozen_ckpt, map_location=device, weights_only=True)
        model.load_state_dict(st, strict=True)
        unfrozen_blocks = model.unfreeze_last_blocks(3)
        ft_params = [
            {"params": [p for p in model.features.parameters() if p.requires_grad], "lr": 3e-5},
            {"params": list(model.leaf_head.parameters()) + list(model.disease_head.parameters()), "lr": 2e-4},
        ]
        ft_opt = torch.optim.AdamW(ft_params, weight_decay=1e-4)
        scheduler = torch.optim.lr_scheduler.CosineAnnealingLR(ft_opt, T_max=finetune_epochs)

        for epoch in range(1, finetune_epochs + 1):
            tr = train_epoch(model, train_loader, ft_opt, leaf_criterion, disease_criterion, device, use_amp, scaler, prep_fn=_prep_batch)
            scheduler.step()
            va = evaluate_split(model, val_loader, device, prep_fn=_prep_batch)
            ft_history.append({"epoch": epoch, "train": tr, "val": va})
            print(
                f"[FineTune E{epoch}/{finetune_epochs}] loss={tr['loss']:.4f} | "
                f"val leaf_f1={va['leaf_f1']:.4f} dis_f1={va['disease_macro_f1']:.4f} comp={va['composite_score']:.4f}"
            )
            if va["composite_score"] > best_ft_score:
                best_ft_score = va["composite_score"]
                best_ft_metrics = va
                save_inference_artifact(model, ft_ckpt)

        if best_ft_score > best_frozen_score:
            selected_stage = "partial_finetuned"

    # Load winning validation model and compute OOD prototypes on train
    winning_ckpt = ft_ckpt if selected_stage == "partial_finetuned" else frozen_ckpt
    st = torch.load(winning_ckpt, map_location=device, weights_only=True)
    model.load_state_dict(st, strict=True)
    prototypes = compute_class_prototypes(model, train_rows, eval_tf, num_classes, device, batch_size=batch_size)

    final_artifact = ARTIFACTS_DIR / "leafguard_mv3small.pt"
    artifact_info = save_inference_artifact(model, final_artifact, prototypes=prototypes)
    elapsed = round(time.perf_counter() - t0, 2)

    report = {
        "model_version": cfg["model_version"],
        "device": device,
        "gpu_name": gpu_name,
        "amp_enabled": use_amp,
        "seed": seed,
        "elapsed_seconds": elapsed,
        "train_samples": len(train_rows),
        "val_samples": len(val_rows),
        "selected_stage": selected_stage,
        "unfrozen_blocks": unfrozen_blocks,
        "best_frozen_val": best_frozen_metrics,
        "best_finetuned_val": best_ft_metrics if ft_history else None,
        "frozen_history": frozen_history,
        "finetune_history": ft_history,
        "artifact": artifact_info,
        "disease_classes": [c["canonical_label"] for c in labels_cfg["disease_classes"]],
    }
    (REPORTS_DIR / "training_report.json").write_text(json.dumps(report, indent=2), encoding="utf-8")
    print(f"[DONE] Selected: {selected_stage} | Artifact: {artifact_info['bytes']} bytes | SHA256: {artifact_info['sha256'][:12]}")
    return report


def main() -> None:
    parser = argparse.ArgumentParser(description="Train LeafGuard AI dual-head MobileNetV3-Small.")
    parser.add_argument("--head-epochs", type=int, default=8)
    parser.add_argument("--finetune-epochs", type=int, default=5)
    parser.add_argument("--batch-size", type=int, default=16)
    parser.add_argument("--preload-max-mb", type=int, default=0, help="Max RAM MB for optional tensor preload (0=lazy disk).")
    parser.add_argument("--resume", action="store_true", help="Resume from latest checkpoint if present.")
    parser.add_argument("--no-finetune", action="store_true")
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--backbone", type=str, default=None, choices=["mobilenet_v3_small", "mobilenet_v3_large", "efficientnet_b0"])
    args = parser.parse_args()
    run_training(
        head_epochs=args.head_epochs,
        finetune_epochs=args.finetune_epochs,
        batch_size=args.batch_size,
        allow_finetune=not args.no_finetune,
        preload_max_mb=args.preload_max_mb,
        resume=args.resume,
        seed=args.seed,
        backbone=args.backbone,
    )


if __name__ == "__main__":
    main()
