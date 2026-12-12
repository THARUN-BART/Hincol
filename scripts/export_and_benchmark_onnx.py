"""Phase 4 helper: export model/ppe_best.pt to ONNX and benchmark vs PyTorch."""

from __future__ import annotations

import statistics
import time
from pathlib import Path

import cv2
from ultralytics import YOLO

MODEL_PATH = Path("model/ppe_best.pt")
SAMPLE_IMAGE = Path("data/samples/sample_gate_violation.jpg")
IMGSZ = 640
RUNS = 10


def bench(model: YOLO, frame, label: str) -> float:
    _ = model.predict(frame, imgsz=IMGSZ, conf=0.25, verbose=False)  # warmup
    times = []
    for _ in range(RUNS):
        t0 = time.perf_counter()
        _ = model.predict(frame, imgsz=IMGSZ, conf=0.25, verbose=False)
        times.append((time.perf_counter() - t0) * 1000.0)
    mean_ms = statistics.mean(times)
    print(f"{label:20s}: mean={mean_ms:.1f} ms | min={min(times):.1f} ms | max={max(times):.1f} ms | fps={1000/mean_ms:.2f}")
    return mean_ms


def main() -> None:
    if not MODEL_PATH.exists():
        raise SystemExit(f"Model not found: {MODEL_PATH}")
    frame = cv2.imread(str(SAMPLE_IMAGE))
    if frame is None:
        raise SystemExit(f"Sample image not found: {SAMPLE_IMAGE} (run scripts/generate_demo_media.py)")

    pt_model = YOLO(str(MODEL_PATH))
    pt_ms = bench(pt_model, frame, "PyTorch (.pt)")

    onnx_path = pt_model.export(format="onnx", imgsz=IMGSZ, simplify=True)
    onnx_model = YOLO(str(onnx_path))
    onnx_ms = bench(onnx_model, frame, "ONNX (.onnx)")

    print(f"Speedup (ONNX vs PyTorch): {pt_ms / onnx_ms:.2f}x")


if __name__ == "__main__":
    main()
