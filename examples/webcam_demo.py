"""Classroom Demo 2: Local webcam live leaf detection and disease screening."""

from __future__ import annotations

import argparse
import sys
import time
from pathlib import Path

import cv2

ROOT_DIR = Path(__file__).resolve().parent.parent
if str(ROOT_DIR) not in sys.path:
    sys.path.insert(0, str(ROOT_DIR))

from examples._overlay import draw_prediction_hud, save_capture
from leafguard_sdk import LeafGuardClient


def main() -> None:
    parser = argparse.ArgumentParser(description="LeafGuard AI — Local Webcam Demo")
    parser.add_argument("--camera", type=int, default=0, help="OpenCV camera index (default: 0).")
    parser.add_argument("--interval", type=float, default=0.5, help="Seconds between model inferences.")
    parser.add_argument("--detect", action="store_true", help="Enable optional SSDLite320 leaf boxes.")
    parser.add_argument("--capture-dir", type=Path, default=Path("captures"), help="Directory for [C] captures.")
    args = parser.parse_args()

    client = LeafGuardClient(enable_detector=args.detect)
    cap = cv2.VideoCapture(args.camera)
    if not cap.isOpened():
        raise RuntimeError(f"Could not open webcam index {args.camera}.")

    last_infer = 0.0
    last_pred = None
    fps_ema = 0.0
    t_prev = time.perf_counter()

    print(f"[WebcamDemo] Loaded {client.model_info()['model_version']}. Press Q/ESC to quit, C to capture.")
    try:
        while True:
            ok, bgr = cap.read()
            if not ok or bgr is None:
                print("[WebcamDemo] Empty frame received; stopping.")
                break

            now = time.perf_counter()
            dt = max(1e-4, now - t_prev)
            t_prev = now
            fps_ema = 0.85 * fps_ema + 0.15 * (1.0 / dt) if fps_ema > 0 else (1.0 / dt)

            if (now - last_infer) >= args.interval:
                last_pred = client.predict_bgr_frame(bgr, include_advisory=False)
                last_infer = now
                print(
                    f"[{last_pred.status}] health={last_pred.health_status} "
                    f"diag={last_pred.diagnosis_status} {last_pred.canonical_label or ''} "
                    f"({last_pred.inference_ms:.1f} ms)"
                )

            hud = draw_prediction_hud(bgr, last_pred, "CONNECTED", fps_ema, f"Webcam:{args.camera}")
            cv2.imshow("LeafGuard AI — Webcam Demo", hud)
            key = cv2.waitKey(1) & 0xFF
            if key in (ord("q"), 27):
                break
            if key == ord("c"):
                saved = save_capture(args.capture_dir, bgr, last_pred, prefix="webcam")
                print(f"[WebcamDemo] Captured -> {saved}")
    finally:
        cap.release()
        cv2.destroyAllWindows()


if __name__ == "__main__":
    main()
