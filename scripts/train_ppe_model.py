"""Train and validate a custom YOLOv8 PPE detection model for HINCOL AI.

Usage:
    .venv\\Scripts\\python.exe scripts/train_ppe_model.py --data models/ppe_dataset.yaml --epochs 50
"""

from __future__ import annotations

import argparse
import shutil
from pathlib import Path

from ultralytics import YOLO


def main() -> None:
    parser = argparse.ArgumentParser(description="Train HINCOL PPE YOLOv8 model")
    parser.add_argument("--data", required=True, help="Path to YOLO dataset YAML")
    parser.add_argument("--base-model", default="yolov8n.pt", help="Base checkpoint (e.g. yolov8n.pt, yolov8s.pt)")
    parser.add_argument("--epochs", type=int, default=50, help="Training epochs")
    parser.add_argument("--imgsz", type=int, default=640, help="Input image size")
    parser.add_argument("--batch", type=int, default=16, help="Batch size")
    parser.add_argument("--device", default="cpu", help="Device ('cpu', '0', etc.)")
    parser.add_argument("--output", default="models/ppe_best.pt", help="Destination for best weights")
    args = parser.parse_args()

    data_path = Path(args.data)
    if not data_path.exists():
        raise FileNotFoundError(f"Dataset config not found: {data_path}")

    model = YOLO(args.base_model)
    results = model.train(
        data=str(data_path),
        epochs=args.epochs,
        imgsz=args.imgsz,
        batch=args.batch,
        device=args.device,
        project="runs/ppe_train",
        name="hincol_ppe",
    )

    best_weights = Path(results.save_dir) / "weights" / "best.pt"
    if not best_weights.exists():
        raise RuntimeError(f"Training completed but {best_weights} was not produced.")

    output_path = Path(args.output)
    output_path.parent.mkdir(parents=True, exist_ok=True)
    shutil.copy2(best_weights, output_path)
    print(f"Exported trained weights to {output_path}")

    # Run validation metrics summary
    trained = YOLO(str(output_path))
    metrics = trained.val(data=str(data_path))
    print(f"Validation mAP50: {metrics.box.map50:.4f}, mAP50-95: {metrics.box.map:.4f}")


if __name__ == "__main__":
    main()
