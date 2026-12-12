"""Generate sample PPE test images and looping surveillance videos for local testing.

Run:
    .venv\\Scripts\\python.exe scripts/generate_demo_media.py
"""

from __future__ import annotations

import sys
from pathlib import Path

import cv2

ROOT = Path(__file__).resolve().parent.parent
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from backend.demo import render_demo_frame  # noqa: E402


def generate_samples(out_dir: Path | None = None) -> list[Path]:
    target = out_dir or (ROOT / "data" / "samples")
    target.mkdir(parents=True, exist_ok=True)
    created: list[Path] = []

    # 1. Sample static test images
    image_specs = [
        ("sample_gate_violation.jpg", "gate", 10, "SAMPLE GATE CAM"),
        ("sample_yard_compliant.jpg", "yard", 100, "SAMPLE YARD CAM"),
        ("sample_production_mixed.jpg", "production", 15, "SAMPLE PROD CAM"),
    ]
    for filename, scene, idx, label in image_specs:
        frame, _ = render_demo_frame(scene=scene, frame_idx=idx, cam_label=label)
        img_path = target / filename
        cv2.imwrite(str(img_path), frame)
        created.append(img_path)

    # 2. Sample MP4 video clips (10 seconds @ 15 fps = 150 frames)
    video_specs = [
        ("sample_gate_feed.mp4", "gate", "GATE SAMPLE VIDEO", 150),
        ("sample_yard_feed.mp4", "yard", "YARD SAMPLE VIDEO", 150),
    ]
    fourcc = cv2.VideoWriter_fourcc(*"mp4v")
    for filename, scene, label, n_frames in video_specs:
        vid_path = target / filename
        writer = cv2.VideoWriter(str(vid_path), fourcc, 15.0, (960, 540))
        for i in range(n_frames):
            frame, _ = render_demo_frame(scene=scene, frame_idx=i, cam_label=label)
            writer.write(frame)
        writer.release()
        created.append(vid_path)

    return created


if __name__ == "__main__":
    files = generate_samples()
    print(f"Generated {len(files)} demo media file(s):")
    for f in files:
        print(f"  - {f}")
