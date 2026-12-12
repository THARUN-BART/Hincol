"""PPE detection engine supporting Ultralytics YOLO weights and explicit demo mode."""

from __future__ import annotations

import os
import tempfile
import threading
from pathlib import Path
from typing import Any

import numpy as np

# Prevent Ultralytics from writing settings into CWD if AppData is read-only
os.environ.setdefault("YOLO_CONFIG_DIR", str(Path(tempfile.gettempdir()) / "ultralytics_cfg"))

from ultralytics import YOLO  # noqa: E402

from backend.demo import annotate_detections, detect_demo_uploaded_frame  # noqa: E402

# Map trained model violation class labels to user-facing PPE item names.
VIOLATION_CLASSES: dict[str, str] = {
    "no_helmet": "Helmet",
    "no_hardhat": "Helmet",
    "head": "Helmet",
    "no_safety_shoes": "Safety shoes",
    "no_shoes": "Safety shoes",
    "no_vest": "Safety jacket",
    "no_safety_vest": "Safety jacket",
    "no_gloves": "Gloves",
    "no_goggles": "Goggles",
    "no_safety_glasses": "Goggles",
    "no_mask": "Face mask",
    "no_face_mask": "Face mask",
}

COMPLIANT_CLASSES: dict[str, str] = {
    "helmet": "Helmet",
    "hardhat": "Helmet",
    "safety_shoes": "Safety shoes",
    "shoes": "Safety shoes",
    "vest": "Safety jacket",
    "safety_vest": "Safety jacket",
    "gloves": "Gloves",
    "goggles": "Goggles",
    "safety_glasses": "Goggles",
    "mask": "Face mask",
    "face_mask": "Face mask",
}

ALL_PPE_TYPES: tuple[str, ...] = (
    "Helmet",
    "Safety jacket",
    "Safety shoes",
    "Gloves",
    "Goggles",
    "Face mask",
)


def _env_bool(name: str, default: bool) -> bool:
    raw = os.getenv(name)
    if raw is None:
        return default
    return raw.strip().lower() in ("1", "true", "yes", "on")


class PPEDetector:
    """Thread-safe wrapper around YOLOv8 PPE inference with optional demo simulation fallback."""

    def __init__(self) -> None:
        self._lock = threading.RLock()
        self.model: YOLO | None = None
        self.model_path: str = os.getenv("MODEL_PATH", "model/ppe_best.pt")
        self.confidence: float = float(os.getenv("CONFIDENCE", "0.45"))
        self.allow_demo_detector: bool = _env_bool("ALLOW_DEMO_DETECTOR", True)
        self.last_error: str | None = None
        self.load_model()

    def load_model(self) -> bool:
        with self._lock:
            self.last_error = None
            path = Path(self.model_path)
            if path.exists() and path.is_file():
                try:
                    model = YOLO(str(path))
                    if hasattr(model, "fuse"):
                        model.fuse()
                    self.model = model
                    return True
                except Exception as exc:
                    self.model = None
                    self.last_error = str(exc)
                    return False
            self.model = None
            return False

    def configure(
        self,
        confidence: float | None = None,
        allow_demo_detector: bool | None = None,
        model_path: str | None = None,
    ) -> dict[str, Any]:
        with self._lock:
            if confidence is not None:
                self.confidence = max(0.1, min(0.95, float(confidence)))
            if allow_demo_detector is not None:
                self.allow_demo_detector = bool(allow_demo_detector)
            if model_path is not None:
                self.model_path = model_path
                self.load_model()
            return self.status()

    @property
    def ready(self) -> bool:
        return self.model is not None

    @property
    def mode(self) -> str:
        if self.model is not None:
            return "YOLO_MODEL"
        if self.allow_demo_detector:
            return "DEMO_SIMULATION"
        return "UNCONFIGURED"

    def status(self) -> dict[str, Any]:
        return {
            "model_ready": self.ready,
            "mode": self.mode,
            "model_path": self.model_path,
            "confidence": round(self.confidence, 2),
            "allow_demo_detector": self.allow_demo_detector,
            "last_error": self.last_error,
            "supported_violations": list(dict.fromkeys(VIOLATION_CLASSES.values())),
        }

    def predict(
        self,
        frame: np.ndarray,
        demo_detections: list[dict[str, Any]] | None = None,
        required_ppe: list[str] | None = None,
    ) -> tuple[np.ndarray, list[dict[str, Any]], str | None, str]:
        """Run PPE detection on a BGR frame.

        Returns ``(annotated_frame, detections, error_message, mode)``.
        """
        required_set = {item.strip() for item in required_ppe} if required_ppe else None

        with self._lock:
            active_model = self.model
            conf_thresh = self.confidence
            demo_allowed = self.allow_demo_detector

            if active_model is not None:
                results = active_model.predict(
                    frame,
                    imgsz=960,
                    conf=conf_thresh,
                    agnostic_nms=True,
                    verbose=False,
                )
                result = results[0]
                detections: list[dict[str, Any]] = []
                names = result.names
                if result.boxes is not None:
                    for box in result.boxes:
                        cls_id = int(box.cls[0].item())
                        label = str(names[cls_id]).strip().lower().replace(" ", "_").replace("-", "_")
                        conf = float(box.conf[0].item())
                        xyxy = [int(v) for v in box.xyxy[0].tolist()]
                        violation = VIOLATION_CLASSES.get(label)
                        if violation and required_set and violation not in required_set:
                            violation = None
                        detections.append({
                            "class": label,
                            "confidence": round(conf, 3),
                            "violation": violation,
                            "bbox": xyxy,
                        })

                # Fallback: if a person is detected with no overlapping helmet on their head region,
                # flag them as NO HELMET (uses strong person 92% recall + helmet 95% precision).
                if not required_set or "Helmet" in required_set:
                    helmets = [d["bbox"] for d in detections if d["class"] in ("helmet", "hardhat")]
                    existing_viols = [d["bbox"] for d in detections if d.get("violation") == "Helmet"]
                    for d in list(detections):
                        if d["class"] != "person":
                            continue
                        px1, py1, px2, py2 = d["bbox"]
                        ph = max(1, py2 - py1)
                        head_zone = [px1, py1, px2, py1 + int(ph * 0.45)]
                        def _overlaps(a: list[int], b: list[int]) -> bool:
                            return not (a[2] < b[0] or a[0] > b[2] or a[3] < b[1] or a[1] > b[3])
                        has_helmet = any(_overlaps(head_zone, h) for h in helmets)
                        has_viol = any(_overlaps(head_zone, v) for v in existing_viols)
                        if not has_helmet and not has_viol:
                            head_box = [px1, py1, px2, py1 + int(ph * 0.32)]
                            detections.append({
                                "class": "no_helmet",
                                "confidence": d["confidence"],
                                "violation": "Helmet",
                                "bbox": head_box,
                            })
                            existing_viols.append(head_box)

                # Draw boxes ONLY for people who are not wearing a helmet (violations only)
                violation_boxes = [d for d in detections if d.get("violation")]
                annotated = annotate_detections(frame, violation_boxes, mode_label="YOLO MODEL (NO HELMET ONLY)")
                return annotated, detections, None, "YOLO_MODEL"

        if demo_allowed:
            if demo_detections is not None:
                filtered = []
                for det in demo_detections:
                    copy_det = dict(det)
                    viol = copy_det.get("violation")
                    if viol and required_set and viol not in required_set:
                        copy_det["violation"] = None
                    if copy_det["confidence"] >= min(conf_thresh, 0.5):
                        filtered.append(copy_det)
                annotated = annotate_detections(frame, filtered, mode_label="DEMO SIMULATION")
                return annotated, filtered, None, "DEMO_SIMULATION"

            detections, mode = detect_demo_uploaded_frame(frame)
            if required_set:
                for det in detections:
                    if det.get("violation") and det["violation"] not in required_set:
                        det["violation"] = None
            annotated = annotate_detections(frame, detections, mode_label="DEMO SIMULATION (NO MODEL)")
            return annotated, detections, None, mode

        return frame, [], "AI model not installed", "UNCONFIGURED"


def summarize_detections(detections: list[dict[str, Any]]) -> dict[str, Any]:
    persons = sum(1 for d in detections if d.get("class") == "person")
    violations = [d for d in detections if d.get("violation")]
    compliant = [d for d in detections if d.get("class") in COMPLIANT_CLASSES]
    total_ppe_checks = len(violations) + len(compliant)
    compliance_rate = (
        round((len(compliant) / total_ppe_checks) * 100, 1)
        if total_ppe_checks > 0
        else (100.0 if persons > 0 else None)
    )
    return {
        "person_count": persons,
        "violation_count": len(violations),
        "compliant_count": len(compliant),
        "compliance_rate": compliance_rate,
        "violation_types": sorted({v["violation"] for v in violations if v.get("violation")}),
    }
