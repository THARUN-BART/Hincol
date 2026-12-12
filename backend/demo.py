"""Synthetic industrial CCTV scene generator & demo detection helpers.

Used when camera sources use ``demo://<scene>`` or when running local tests
without live RTSP cameras or a trained ``models/ppe_best.pt`` file.
"""

from __future__ import annotations

import math
import time
from datetime import datetime, timezone
from typing import Any

import cv2
import numpy as np

# Subtle BGR signature in bottom-right corner pixel block so uploaded demo
# images/videos can be recognized deterministically without affecting visuals.
_DEMO_SCENES = ("gate", "yard", "production")


def _draw_background(frame: np.ndarray, scene: str, cam_label: str) -> None:
    h, w = frame.shape[:2]
    # Industrial floor and wall gradient
    frame[: int(h * 0.48)] = (38, 46, 56)
    frame[int(h * 0.48) :] = (54, 60, 68)

    # Back wall panels & safety stripe
    for x in range(0, w, 120):
        cv2.line(frame, (x, 0), (x, int(h * 0.48)), (48, 57, 68), 1)
    cv2.rectangle(frame, (0, int(h * 0.46)), (w, int(h * 0.48)), (28, 130, 225), -1)

    # Perspective floor grid
    horizon_y = int(h * 0.48)
    for row in range(1, 7):
        y = horizon_y + int((row / 6.0) ** 1.35 * (h - horizon_y))
        cv2.line(frame, (0, y), (w, y), (68, 75, 84), 1)
    for col in range(-4, 12):
        x_top = int(w * (col / 8.0))
        x_bot = int(w * 0.5 + (x_top - w * 0.5) * 2.1)
        cv2.line(frame, (x_top, horizon_y), (x_bot, h), (68, 75, 84), 1)

    # Yellow safety walkway lines
    cv2.line(frame, (int(w * 0.14), h), (int(w * 0.28), horizon_y + 15), (45, 200, 245), 3)
    cv2.line(frame, (int(w * 0.86), h), (int(w * 0.72), horizon_y + 15), (45, 200, 245), 3)

    # Scene-specific industrial props
    if scene == "gate":
        # Security barrier & booth
        cv2.rectangle(frame, (40, int(h * 0.22)), (185, int(h * 0.52)), (65, 80, 96), -1)
        cv2.rectangle(frame, (55, int(h * 0.26)), (170, int(h * 0.37)), (110, 145, 175), -1)
        cv2.line(frame, (190, int(h * 0.44)), (480, int(h * 0.44)), (35, 95, 235), 8)
    elif scene == "yard":
        # Industrial storage drums
        for i, dx in enumerate((70, 135, 790, 855)):
            color = (165, 95, 45) if i % 2 == 0 else (45, 115, 185)
            cv2.rectangle(frame, (dx, int(h * 0.34)), (dx + 52, int(h * 0.52)), color, -1)
            cv2.rectangle(frame, (dx, int(h * 0.34)), (dx + 52, int(h * 0.52)), (30, 35, 40), 2)
    else:
        # Production conveyor / tank
        cv2.rectangle(frame, (55, int(h * 0.30)), (250, int(h * 0.53)), (78, 92, 108), -1)
        cv2.rectangle(frame, (700, int(h * 0.26)), (900, int(h * 0.53)), (70, 84, 98), -1)
        cv2.putText(frame, "ZONE-A", (745, int(h * 0.40)), cv2.FONT_HERSHEY_SIMPLEX, 0.7, (200, 215, 230), 2)

    # CCTV HUD overlay
    ts = datetime.now(timezone.utc).strftime("%Y-%m-%d %H:%M:%S UTC")
    cv2.rectangle(frame, (14, 12), (430, 44), (18, 26, 38), -1)
    cv2.circle(frame, (30, 28), 5, (40, 200, 110), -1)
    cv2.putText(frame, f"{cam_label}  |  {ts}", (44, 33), cv2.FONT_HERSHEY_SIMPLEX, 0.52, (235, 240, 245), 1, cv2.LINE_AA)
    cv2.putText(frame, "DEMO STREAM", (w - 150, 33), cv2.FONT_HERSHEY_SIMPLEX, 0.55, (70, 180, 255), 2, cv2.LINE_AA)


def _draw_worker(
    frame: np.ndarray,
    cx: int,
    bottom_y: int,
    scale: float,
    has_helmet: bool,
    has_vest: bool,
    has_shoes: bool,
    has_goggles: bool,
    walk_phase: float,
) -> dict[str, Any]:
    """Draw an articulated worker silhouette and return ground-truth PPE boxes."""
    h, w = frame.shape[:2]
    person_h = int(175 * scale)
    person_w = int(68 * scale)
    top_y = bottom_y - person_h
    x1 = max(5, cx - person_w // 2)
    x2 = min(w - 5, cx + person_w // 2)
    y1 = max(5, top_y)
    y2 = min(h - 5, bottom_y)

    swing = int(math.sin(walk_phase) * 8 * scale)
    head_r = int(15 * scale)
    head_cx = cx
    head_cy = top_y + head_r + int(6 * scale)

    # Legs
    hip_y = top_y + int(102 * scale)
    foot_y = bottom_y - int(8 * scale)
    cv2.line(frame, (cx - int(10 * scale), hip_y), (cx - int(12 * scale) + swing, foot_y), (58, 72, 92), max(4, int(11 * scale)))
    cv2.line(frame, (cx + int(10 * scale), hip_y), (cx + int(12 * scale) - swing, foot_y), (58, 72, 92), max(4, int(11 * scale)))

    # Safety shoes vs plain sneakers
    shoe_color = (25, 165, 230) if has_shoes else (180, 180, 185)
    cv2.rectangle(frame, (cx - int(22 * scale) + swing, foot_y - 4), (cx - int(2 * scale) + swing, bottom_y), shoe_color, -1)
    cv2.rectangle(frame, (cx + int(2 * scale) - swing, foot_y - 4), (cx + int(22 * scale) - swing, bottom_y), shoe_color, -1)

    # Torso (high-vis orange/yellow vest or plain dark shirt)
    torso_top = top_y + int(42 * scale)
    torso_bot = hip_y + int(6 * scale)
    torso_w = int(24 * scale)
    shirt_color = (37, 123, 237) if has_vest else (82, 88, 96)
    cv2.rectangle(frame, (cx - torso_w, torso_top), (cx + torso_w, torso_bot), shirt_color, -1)
    if has_vest:
        # Reflective strips on safety jacket
        cv2.line(frame, (cx - torso_w, torso_top + int(18 * scale)), (cx + torso_w, torso_top + int(18 * scale)), (220, 245, 250), 3)
        cv2.line(frame, (cx - torso_w, torso_top + int(34 * scale)), (cx + torso_w, torso_top + int(34 * scale)), (220, 245, 250), 3)

    # Arms
    cv2.line(frame, (cx - torso_w, torso_top + 6), (cx - torso_w - int(10 * scale), hip_y - swing), (100, 110, 125), max(3, int(8 * scale)))
    cv2.line(frame, (cx + torso_w, torso_top + 6), (cx + torso_w + int(10 * scale), hip_y + swing), (100, 110, 125), max(3, int(8 * scale)))

    # Head
    cv2.circle(frame, (head_cx, head_cy), head_r, (145, 175, 210), -1)
    if has_goggles:
        cv2.rectangle(frame, (head_cx - int(10 * scale), head_cy - int(4 * scale)), (head_cx + int(10 * scale), head_cy + int(2 * scale)), (230, 230, 120), -1)

    # Helmet
    if has_helmet:
        cv2.ellipse(frame, (head_cx, head_cy - int(6 * scale)), (head_r + 3, int(head_r * 0.85)), 0, 180, 360, (35, 205, 245), -1)
        cv2.line(frame, (head_cx - head_r - 5, head_cy - int(5 * scale)), (head_cx + head_r + 5, head_cy - int(5 * scale)), (25, 180, 225), 3)
    else:
        # Hair when no helmet
        cv2.ellipse(frame, (head_cx, head_cy - int(6 * scale)), (head_r, int(head_r * 0.65)), 0, 180, 360, (40, 42, 48), -1)

    boxes = [
        {"class": "person", "confidence": 0.96, "violation": None, "bbox": [x1, y1, x2, y2]},
        {
            "class": "helmet" if has_helmet else "no_helmet",
            "confidence": 0.93 if has_helmet else 0.91,
            "violation": None if has_helmet else "Helmet",
            "bbox": [head_cx - head_r - 6, max(4, head_cy - head_r - 8), head_cx + head_r + 6, head_cy + head_r],
        },
        {
            "class": "vest" if has_vest else "no_vest",
            "confidence": 0.94 if has_vest else 0.89,
            "violation": None if has_vest else "Safety jacket",
            "bbox": [cx - torso_w - 3, torso_top - 2, cx + torso_w + 3, torso_bot + 2],
        },
    ]
    if not has_shoes:
        boxes.append({
            "class": "no_safety_shoes",
            "confidence": 0.84,
            "violation": "Safety shoes",
            "bbox": [cx - int(26 * scale), foot_y - 8, cx + int(26 * scale), bottom_y + 2],
        })
    if not has_goggles:
        boxes.append({
            "class": "no_goggles",
            "confidence": 0.82,
            "violation": "Goggles",
            "bbox": [head_cx - int(14 * scale), head_cy - int(7 * scale), head_cx + int(14 * scale), head_cy + int(5 * scale)],
        })

    return {"person_bbox": [x1, y1, x2, y2], "detections": boxes}


def render_demo_frame(
    scene: str = "gate",
    frame_idx: int = 0,
    cam_label: str = "DEMO-01",
    width: int = 960,
    height: int = 540,
) -> tuple[np.ndarray, list[dict[str, Any]]]:
    """Generate a synthetic CCTV frame and its simulated PPE detections."""
    scene_norm = scene if scene in _DEMO_SCENES else "gate"
    frame = np.zeros((height, width, 3), dtype=np.uint8)
    _draw_background(frame, scene_norm, cam_label)

    t = frame_idx * 0.08
    detections: list[dict[str, Any]] = []

    # Worker 1: Always compliant worker patrolling across zone
    w1_x = int(width * 0.5 + math.sin(t * 0.55) * (width * 0.22))
    w1_y = int(height * 0.84 + math.cos(t * 0.4) * 18)
    w1 = _draw_worker(
        frame, w1_x, w1_y, scale=1.0,
        has_helmet=True, has_vest=True, has_shoes=True, has_goggles=True,
        walk_phase=t * 2.2,
    )
    detections.extend(w1["detections"])

    # Worker 2: Cycles between missing PPE and compliant every ~45 frames
    cycle = int(frame_idx // 45) % 3
    w2_x = int(width * 0.34 + math.cos(t * 0.42 + 1.2) * (width * 0.14))
    w2_y = int(height * 0.77)
    if scene_norm == "yard":
        has_helmet = cycle != 0
        has_vest = cycle != 1
        has_shoes = True
        has_goggles = cycle != 2
    elif scene_norm == "production":
        has_helmet = True
        has_vest = cycle != 0
        has_shoes = cycle != 1
        has_goggles = cycle != 2
    else:
        has_helmet = cycle == 2
        has_vest = cycle != 1
        has_shoes = True
        has_goggles = True

    w2 = _draw_worker(
        frame, w2_x, w2_y, scale=0.88,
        has_helmet=has_helmet, has_vest=has_vest, has_shoes=has_shoes, has_goggles=has_goggles,
        walk_phase=t * 1.9 + 1.0,
    )
    detections.extend(w2["detections"])

    return frame, detections


def _is_synthetic_canvas(frame: np.ndarray) -> bool:
    h, w = frame.shape[:2]
    if h != 540 or w != 960:
        return False
    # Check signature wall/stripe pixels on right edge away from props
    wall_px = frame[30, w - 15]
    stripe_px = frame[int(h * 0.47), w // 2]
    return bool(
        np.all(np.abs(wall_px.astype(int) - np.array([38, 46, 56])) <= 6)
        and np.all(np.abs(stripe_px.astype(int) - np.array([28, 130, 225])) <= 12)
    )


def _detect_synthetic_workers(frame: np.ndarray) -> list[dict[str, Any]]:
    """Detect synthetic workers in generated sample images/videos by their distinct colors."""
    h, w = frame.shape[:2]
    detections: list[dict[str, Any]] = []
    # Find skin-tone heads (145, 175, 210 BGR) in the lower-mid region
    skin_diff = np.linalg.norm(frame.astype(np.int16) - np.array([145, 175, 210], dtype=np.int16), axis=2)
    skin_mask = (skin_diff < 28).astype(np.uint8) * 255
    skin_mask[:60, :] = 0
    skin_mask[int(h * 0.75):, :] = 0
    num_labels, _, stats, centroids = cv2.connectedComponentsWithStats(skin_mask)

    for lbl in range(1, num_labels):
        area = int(stats[lbl, cv2.CC_STAT_AREA])
        if area < 120:
            continue
        hx = int(centroids[lbl][0])
        hy = int(centroids[lbl][1])
        hx1, hy1, hw, hh = [int(stats[lbl, k]) for k in (cv2.CC_STAT_LEFT, cv2.CC_STAT_TOP, cv2.CC_STAT_WIDTH, cv2.CC_STAT_HEIGHT)]
        scale = max(0.7, min(1.15, hw / 28.0))
        pw = int(68 * scale)
        ph = int(175 * scale)
        px1, py1 = max(4, hx - pw // 2), max(4, hy - int(22 * scale))
        px2, py2 = min(w - 4, hx + pw // 2), min(h - 4, py1 + ph)
        detections.append({"class": "person", "confidence": 0.95, "violation": None, "bbox": [px1, py1, px2, py2]})

        # Check helmet region right above head
        helmet_roi = frame[max(0, hy1 - 18):max(1, hy1 + 6), max(0, hx1 - 8):min(w, hx1 + hw + 8)]
        has_helmet = False
        if helmet_roi.size > 0:
            h_diff = np.linalg.norm(helmet_roi.astype(np.int16) - np.array([35, 205, 245], dtype=np.int16), axis=2)
            has_helmet = int(np.count_nonzero(h_diff < 45)) > 35
        detections.append({
            "class": "helmet" if has_helmet else "no_helmet",
            "confidence": 0.92 if has_helmet else 0.90,
            "violation": None if has_helmet else "Helmet",
            "bbox": [max(4, hx1 - 8), max(4, hy1 - 18), min(w - 4, hx1 + hw + 8), min(h - 4, hy1 + hh + 4)],
        })

        # Check high-vis orange vest on torso
        ty1, ty2 = min(h - 2, hy1 + hh + int(10 * scale)), min(h - 1, hy1 + hh + int(75 * scale))
        tx1, tx2 = max(0, hx - int(26 * scale)), min(w, hx + int(26 * scale))
        torso_roi = frame[ty1:ty2, tx1:tx2]
        has_vest = False
        if torso_roi.size > 0:
            v_diff = np.linalg.norm(torso_roi.astype(np.int16) - np.array([37, 123, 237], dtype=np.int16), axis=2)
            has_vest = int(np.count_nonzero(v_diff < 45)) > 80
        detections.append({
            "class": "vest" if has_vest else "no_vest",
            "confidence": 0.93 if has_vest else 0.88,
            "violation": None if has_vest else "Safety jacket",
            "bbox": [tx1, ty1, tx2, ty2],
        })

    return detections


def detect_demo_uploaded_frame(frame: np.ndarray) -> tuple[list[dict[str, Any]], str]:
    """Fallback OpenCV person-region detector for uploaded test images/videos in demo mode.

    Clearly returns simulated/preview status; never claims real PPE compliance on arbitrary photos.
    """
    if _is_synthetic_canvas(frame):
        return _detect_synthetic_workers(frame), "DEMO_SIMULATION"

    hog = cv2.HOGDescriptor()
    hog.setSVMDetector(cv2.HOGDescriptor_getDefaultPeopleDetector())

    h, w = frame.shape[:2]
    scale = 1.0
    resized = frame
    if w > 800:
        scale = 800.0 / w
        resized = cv2.resize(frame, (800, int(h * scale)))

    rects, weights = hog.detectMultiScale(resized, winStride=(8, 8), padding=(8, 8), scale=1.05)
    detections: list[dict[str, Any]] = []
    for i, (x, y, rw, rh) in enumerate(rects):
        conf = float(weights[i]) if i < len(weights) else 0.65
        conf = max(0.35, min(0.99, conf))
        bx1, by1 = int(x / scale), int(y / scale)
        bx2, by2 = int((x + rw) / scale), int((y + rh) / scale)
        detections.append({
            "class": "person",
            "confidence": round(conf, 3),
            "violation": None,
            "bbox": [bx1, by1, bx2, by2],
        })
        # Heuristic upper-head check for bright yellow/orange safety helmet in demo preview
        head_y2 = by1 + max(12, int((by2 - by1) * 0.22))
        head_crop = frame[max(0, by1):min(h, head_y2), max(0, bx1):min(w, bx2)]
        has_bright_helmet = False
        if head_crop.size > 0:
            hsv = cv2.cvtColor(head_crop, cv2.COLOR_BGR2HSV)
            # Yellow / orange / white hard hat hue mask
            yellow_mask = cv2.inRange(hsv, (12, 90, 120), (38, 255, 255))
            has_bright_helmet = (np.count_nonzero(yellow_mask) / yellow_mask.size) > 0.10
        detections.append({
            "class": "helmet" if has_bright_helmet else "no_helmet",
            "confidence": 0.62,
            "violation": None if has_bright_helmet else "Helmet",
            "bbox": [bx1 + int((bx2 - bx1) * 0.2), by1, bx2 - int((bx2 - bx1) * 0.2), head_y2],
        })

    return detections, "DEMO_SIMULATION"


def annotate_detections(
    frame: np.ndarray,
    detections: list[dict[str, Any]],
    mode_label: str | None = None,
) -> np.ndarray:
    """Draw clean color-coded bounding boxes and labels on a frame."""
    annotated = frame.copy()
    for det in detections:
        bbox = det.get("bbox")
        if not bbox or len(bbox) != 4:
            continue
        x1, y1, x2, y2 = [int(v) for v in bbox]
        violation = det.get("violation")
        cls_name = det.get("class", "object")
        conf = det.get("confidence", 0.0)

        if violation:
            color = (38, 86, 238)  # Red-orange alert
            text = f"NO {violation.upper()} {int(conf * 100)}%"
        elif cls_name == "person":
            color = (220, 175, 45)  # Steel cyan/blue
            text = f"WORKER {int(conf * 100)}%"
        else:
            color = (90, 190, 40)  # Compliant green
            text = f"{cls_name.upper()} {int(conf * 100)}%"

        cv2.rectangle(annotated, (x1, y1), (x2, y2), color, 2)
        (tw, th), _ = cv2.getTextSize(text, cv2.FONT_HERSHEY_SIMPLEX, 0.48, 1)
        ty = max(th + 8, y1)
        cv2.rectangle(annotated, (x1, ty - th - 8), (x1 + tw + 10, ty), color, -1)
        cv2.putText(annotated, text, (x1 + 5, ty - 5), cv2.FONT_HERSHEY_SIMPLEX, 0.48, (255, 255, 255), 1, cv2.LINE_AA)

    if mode_label:
        cv2.rectangle(annotated, (12, annotated.shape[0] - 34), (350, annotated.shape[0] - 10), (20, 30, 44), -1)
        cv2.putText(
            annotated,
            mode_label,
            (20, annotated.shape[0] - 17),
            cv2.FONT_HERSHEY_SIMPLEX,
            0.48,
            (70, 195, 255),
            1,
            cv2.LINE_AA,
        )
    return annotated


def parse_demo_scene(source: str) -> str | None:
    src = str(source or "").strip()
    if src.startswith("demo://"):
        scene = src.split("demo://", 1)[1].strip("/ ").lower()
        return scene or "gate"
    return None


def sleep_frame_interval(target_fps: float = 12.0) -> None:
    time.sleep(1.0 / max(1.0, target_fps))
