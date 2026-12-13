"""Example: deterministic recorded drone MP4 replay via FrameSource."""

import sys
from pathlib import Path
from leafguard_sdk import LeafGuardClient, VideoFileFrameSource

if len(sys.argv) < 2:
    print("Usage: python examples/drone_video_replay.py <path/to/flight_video.mp4>")
    sys.exit(0)

video_path = Path(sys.argv[1])
client = LeafGuardClient(device="cpu")
source = VideoFileFrameSource(video_path, sample_fps=3.0, max_frames=300)
report = client.analyze_video(source)
print(
    f"Processed {report.sampled_frames_processed}/{report.total_frames_read} frames "
    f"(dropped {report.dropped_frames}) | p95={report.p95_ms} ms | FPS={report.sustained_fps}"
)
print("Status counts:", report.status_counts)
print("Condition counts:", report.condition_counts)
