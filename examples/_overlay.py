"""Shared OpenCV HUD overlay and capture helper for classroom live/video demos."""

from __future__ import annotations

import json
from dataclasses import asdict
from datetime import datetime
from pathlib import Path
from typing import TYPE_CHECKING

import cv2
import numpy as np

if TYPE_CHECKING:
    from leafguard_sdk.schemas import PredictionOutput


def draw_prediction_hud(
    bgr: np.ndarray,
    pred: PredictionOutput | None,
    conn_status: str,
    processed_fps: float,
    source_label: str,
) -> np.ndarray:
    """Draw a clean, legible status HUD and real localization boxes on a BGR frame."""
    canvas = bgr.copy()
    h, w = canvas.shape[:2]

    if pred and pred.localization:
        for box_item in pred.localization:
            x1, y1, x2, y2 = [int(round(v)) for v in box_item["bbox"]]
            cv2.rectangle(canvas, (x1, y1), (x2, y2), (46, 204, 113), 2)
            cv2.putText(
                canvas,
                f"leaf {box_item['score']:.2f}",
                (x1, max(18, y1 - 6)),
                cv2.FONT_HERSHEY_SIMPLEX,
                0.55,
                (46, 204, 113),
                2,
            )

    overlay = canvas.copy()
    bar_h = min(132, max(105, int(h * 0.22)))
    cv2.rectangle(overlay, (0, 0), (w, bar_h), (20, 24, 22), -1)
    cv2.addWeighted(overlay, 0.72, canvas, 0.28, 0, canvas)

    font = cv2.FONT_HERSHEY_SIMPLEX
    header = f"LeafGuard AI | {source_label} | Link: {conn_status} | FPS: {processed_fps:.1f}"
    cv2.putText(canvas, header, (14, 26), font, 0.62, (235, 242, 238), 2)

    if pred is None:
        cv2.putText(canvas, "Waiting for first inference...", (14, 58), font, 0.65, (200, 210, 205), 2)
    else:
        leaf_txt = f"Leaf: {pred.status} ({(pred.leaf_score or 0.0)*100:.1f}%)"
        health_txt = f"Health: {pred.health_status or 'N/A'}"
        if pred.diagnosis_status == "SUPPORTED":
            diag_txt = f"Diagnosis: {pred.crop} - {pred.disease} ({(pred.disease_score or 0.0)*100:.1f}%)"
            color = (110, 235, 145) if pred.health_status == "HEALTHY" else (80, 190, 255)
        elif pred.diagnosis_status == "UNSUPPORTED":
            diag_txt = "Diagnosis: UNSUPPORTED / OOD crop or condition"
            color = (80, 210, 255)
        elif pred.diagnosis_status == "NOT_APPLICABLE":
            diag_txt = "Diagnosis: Non-leaf rejected"
            color = (120, 140, 240)
        else:
            diag_txt = f"Diagnosis: {pred.diagnosis_status} (below threshold)"
            color = (160, 220, 255)

        cv2.putText(canvas, f"{leaf_txt} | {health_txt}", (14, 56), font, 0.62, (255, 255, 255), 2)
        cv2.putText(canvas, diag_txt, (14, 86), font, 0.66, color, 2)
        meta = f"Model: {pred.model_version} | Latency: {pred.inference_ms:.1f} ms | [Q/ESC]=Quit [C]=Capture"
        cv2.putText(canvas, meta, (14, 114), font, 0.50, (190, 200, 195), 1)
    return canvas


def save_capture(out_dir: Path, bgr: np.ndarray, pred: PredictionOutput | None, prefix: str = "capture") -> Path:
    """Save raw BGR frame + prediction JSON metadata locally."""
    out_dir.mkdir(parents=True, exist_ok=True)
    ts = datetime.now().strftime("%Y%m%d_%H%M%S_%f")[:-3]
    img_path = out_dir / f"{prefix}_{ts}.jpg"
    cv2.imwrite(str(img_path), bgr)
    if pred is not None:
        meta_path = out_dir / f"{prefix}_{ts}.json"
        meta_path.write_text(json.dumps(asdict(pred), indent=2, default=str), encoding="utf-8")
    return img_path
