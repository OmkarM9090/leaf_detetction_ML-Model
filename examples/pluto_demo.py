"""Classroom Demo 4: Official Drona Aviation Pluto camera live leaf & disease screening."""

from __future__ import annotations

import argparse
import sys
import time
from pathlib import Path

import cv2
import numpy as np

ROOT_DIR = Path(__file__).resolve().parent.parent
if str(ROOT_DIR) not in sys.path:
    sys.path.insert(0, str(ROOT_DIR))

from examples._overlay import draw_prediction_hud, save_capture
from leafguard_sdk import LeafGuardClient, PlutoCamFrameSource


def main() -> None:
    parser = argparse.ArgumentParser(description="LeafGuard AI — Official Drona Pluto Camera Demo")
    parser.add_argument("--width", type=int, default=1280, help="Decoded frame width (default: 1280).")
    parser.add_argument("--height", type=int, default=720, help="Decoded frame height (default: 720).")
    parser.add_argument("--no-scale", action="store_true", help="Read native resolution without FFmpeg scaling.")
    parser.add_argument("--interval", type=float, default=0.5, help="Seconds between model inferences.")
    parser.add_argument("--sample-fps", type=float, default=10.0, help="Max camera display FPS.")
    parser.add_argument("--detect", action="store_true", help="Enable optional SSDLite320 leaf boxes.")
    parser.add_argument("--capture-dir", type=Path, default=Path("captures"), help="Directory for [C] captures.")
    args = parser.parse_args()

    client = LeafGuardClient(enable_detector=args.detect)
    print(f"[PlutoDemo] Model ready: {client.model_info()['model_version']} ({client.model_info()['inference_mode']})")
    print("[PlutoDemo] Connect PC to Pluto camera Wi-Fi first. Press Q/ESC to quit, C to capture.")

    last_infer = 0.0
    last_pred = None
    fps_ema = 0.0
    t_prev = time.perf_counter()

    with PlutoCamFrameSource(
        width=args.width,
        height=args.height,
        scale_output=not args.no_scale,
        sample_fps=args.sample_fps,
    ) as cam:
        try:
            for pkt in cam.frames():
                now = time.perf_counter()
                dt = max(1e-4, now - t_prev)
                t_prev = now
                fps_ema = 0.85 * fps_ema + 0.15 * (1.0 / dt) if fps_ema > 0 else (1.0 / dt)

                bgr = np.asarray(pkt.rgb_image)[:, :, ::-1].copy()
                if (now - last_infer) >= args.interval:
                    last_pred = client.predict_image(pkt.rgb_image, include_advisory=False)
                    last_infer = now
                    print(
                        f"[Frame {pkt.frame_id}] leaf={last_pred.status} health={last_pred.health_status} "
                        f"diag={last_pred.diagnosis_status} {last_pred.canonical_label or ''} "
                        f"({last_pred.inference_ms:.1f} ms)"
                    )

                hud = draw_prediction_hud(bgr, last_pred, "CONNECTED", fps_ema, f"Pluto {args.width}x{args.height}")
                cv2.imshow("LeafGuard AI — Pluto Drone Demo", hud)
                key = cv2.waitKey(1) & 0xFF
                if key in (ord("q"), 27):
                    break
                if key == ord("c"):
                    saved = save_capture(args.capture_dir, bgr, last_pred, prefix="pluto")
                    print(f"[PlutoDemo] Saved capture -> {saved}")
        finally:
            cv2.destroyAllWindows()


if __name__ == "__main__":
    main()
