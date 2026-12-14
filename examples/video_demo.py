"""Classroom Demo 3: Recorded MP4/video replay and screening."""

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

from examples._overlay import draw_prediction_hud
from leafguard_sdk import LeafGuardClient, VideoFileFrameSource


def main() -> None:
    parser = argparse.ArgumentParser(description="LeafGuard AI — Recorded Video Demo")
    parser.add_argument("--video", type=Path, required=True, help="Path to recorded MP4/AVI video.")
    parser.add_argument("--fps", type=float, default=3.0, help="Sampling rate (frames per second).")
    parser.add_argument("--max-frames", type=int, default=120, help="Maximum sampled frames.")
    parser.add_argument("--detect", action="store_true", help="Enable optional SSDLite320 leaf boxes.")
    parser.add_argument("--show", action="store_true", help="Display annotated OpenCV playback window.")
    args = parser.parse_args()

    client = LeafGuardClient(enable_detector=args.detect)
    print(f"[VideoDemo] Analyzing {args.video} with {client.model_info()['model_version']} ...")

    if not args.show:
        report = client.analyze_video(args.video, sample_fps=args.fps, max_frames=args.max_frames)
        print(
            f"Sampled={report.sampled_frames}, LeafFrames={report.leaf_frames}, "
            f"Dominant={report.dominant_canonical_label}, MeanLatency={report.mean_inference_ms:.2f} ms"
        )
        return

    with VideoFileFrameSource(args.video, sample_fps=args.fps, max_frames=args.max_frames) as src:
        t_prev = time.perf_counter()
        for pkt in src.frames():
            pred = client.predict_image(pkt.rgb_image, include_advisory=False)
            now = time.perf_counter()
            fps = 1.0 / max(1e-4, now - t_prev)
            t_prev = now
            bgr = np.asarray(pkt.rgb_image)[:, :, ::-1].copy()
            hud = draw_prediction_hud(bgr, pred, "REPLAY", fps, args.video.name)
            cv2.imshow("LeafGuard AI — Video Replay", hud)
            key = cv2.waitKey(1) & 0xFF
            if key in (ord("q"), 27):
                break
        cv2.destroyAllWindows()


if __name__ == "__main__":
    main()
