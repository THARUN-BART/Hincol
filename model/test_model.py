"""Standalone script to test model/ppe_best.pt on an image."""

import sys
from pathlib import Path
from ultralytics import YOLO

MODEL_PATH = Path(__file__).resolve().parent / "ppe_best.pt"
DEFAULT_IMAGE = Path.home() / "Downloads" / "without.webg"


def main() -> None:
    image_path = Path(sys.argv[1]) if len(sys.argv) > 1 else DEFAULT_IMAGE
    if not image_path.exists():
        print(f"Image not found: {image_path}")
        print(f"Usage: python model/test_model.py <path-to-image>")
        sys.exit(1)

    model = YOLO(str(MODEL_PATH))
    results = model(str(image_path), save=True)
    result = results[0]

    print(f"Model: {MODEL_PATH}")
    print(f"Image: {image_path}")
    print(f"Classes: {model.names}")
    print(f"Detections ({len(result.boxes)}):")
    for box in result.boxes:
        cls_name = model.names[int(box.cls)]
        conf = round(float(box.conf), 3)
        coords = [round(x, 1) for x in box.xyxy[0].tolist()]
        print(f"  - {cls_name}: conf={conf}, box={coords}")

    print(f"Saved annotated image to: {result.save_dir}")


if __name__ == "__main__":
    main()
