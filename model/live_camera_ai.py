import json
import os
import sys
from pathlib import Path

# Must be set BEFORE importing cv2
os.environ["OPENCV_FFMPEG_CAPTURE_OPTIONS"] = (
    "rtsp_transport;tcp|fflags;nobuffer|flags;low_delay|max_delay;500000|stimeout;10000000"
)
os.environ["OPENCV_LOG_LEVEL"] = "ERROR"
os.environ["OPENCV_FFMPEG_LOGLEVEL"] = "-8"

import cv2
from ultralytics import YOLO

ROOT = Path(__file__).resolve().parent.parent
MODEL_PATH = Path(__file__).resolve().parent / "ppe_best.pt"
CAMERAS_FILE = ROOT / "cameras.json"
CONF_THRESH = float(os.getenv("CONFIDENCE", "0.25"))
DISPLAY_MAX_WIDTH = 1280


def load_cameras() -> list[dict]:
    data = json.loads(CAMERAS_FILE.read_text(encoding="utf-8"))
    return [c for c in data.get("cameras", []) if c.get("source", "").startswith("rtsp://")]


def open_stream(url: str) -> cv2.VideoCapture:
    cap = cv2.VideoCapture(url, cv2.CAP_FFMPEG)
    cap.set(cv2.CAP_PROP_BUFFERSIZE, 1)
    return cap


def draw_boxes(frame, result, names: dict) -> None:
    if result.boxes is None:
        return
    for box in result.boxes:
        cls_id = int(box.cls[0].item())
        label = str(names[cls_id]).strip().lower()
        conf = float(box.conf[0].item())
        x1, y1, x2, y2 = [int(v) for v in box.xyxy[0].tolist()]

        if label == "no_helmet":
            color = (38, 60, 238)  # Red
            text = f"NO HELMET {int(conf * 100)}%"
        elif label == "helmet":
            color = (60, 195, 60)  # Green
            text = f"HELMET {int(conf * 100)}%"
        else:
            color = (220, 175, 45)  # Blue/cyan for person
            text = f"{label.upper()} {int(conf * 100)}%"

        cv2.rectangle(frame, (x1, y1), (x2, y2), color, 2)
        (tw, th), _ = cv2.getTextSize(text, cv2.FONT_HERSHEY_SIMPLEX, 0.55, 2)
        ty = max(th + 8, y1)
        cv2.rectangle(frame, (x1, ty - th - 8), (x1 + tw + 10, ty), color, -1)
        cv2.putText(frame, text, (x1 + 5, ty - 5), cv2.FONT_HERSHEY_SIMPLEX, 0.55, (255, 255, 255), 2, cv2.LINE_AA)


def main() -> None:
    cameras = load_cameras()
    if not cameras:
        print("No RTSP cameras found in cameras.json")
        sys.exit(1)

    idx = 0
    if len(sys.argv) > 1:
        wanted = sys.argv[1].strip()
        match = next(
            (i for i, c in enumerate(cameras) if wanted in c["id"] or f"CH-{wanted}" in c["name"]),
            None,
        )
        if match is not None:
            idx = match

    print(f"Loading model: {MODEL_PATH}")
    model = YOLO(str(MODEL_PATH))

    win = "HINCOL AI - Live PPE Camera (n=next, p=prev, f=fullscreen, q=quit)"
    cv2.namedWindow(win, cv2.WINDOW_NORMAL)
    fullscreen = False
    cap = None

    try:
        while True:
            cam = cameras[idx]
            if cap is None or not cap.isOpened():
                print(f"Connecting to {cam['name']} ({cam['id']})...")
                cap = open_stream(cam["source"])

            if not cap.isOpened():
                print(f"Failed to open {cam['id']}, press 'n' for next or 'q' to quit.")
                cap.release()
                cap = None
                key = cv2.waitKey(1000) & 0xFF
            else:
                ok, frame = cap.read()
                if not ok or frame is None:
                    cap.release()
                    cap = None
                    continue

                h, w = frame.shape[:2]
                if w > DISPLAY_MAX_WIDTH:
                    scale = DISPLAY_MAX_WIDTH / w
                    frame = cv2.resize(frame, (DISPLAY_MAX_WIDTH, int(h * scale)), interpolation=cv2.INTER_AREA)

                results = model.predict(frame, conf=CONF_THRESH, agnostic_nms=True, verbose=False)
                draw_boxes(frame, results[0], model.names)

                cv2.rectangle(frame, (10, 10), (430, 42), (18, 26, 40), -1)
                cv2.putText(
                    frame,
                    f"{cam['name']}  |  conf={CONF_THRESH}  |  n/p/f/q",
                    (18, 32),
                    cv2.FONT_HERSHEY_SIMPLEX,
                    0.55,
                    (230, 237, 247),
                    1,
                    cv2.LINE_AA,
                )

                cv2.imshow(win, frame)
                key = cv2.waitKey(1) & 0xFF

            if key in (ord("q"), 27):
                break
            elif key == ord("n"):
                if cap is not None:
                    cap.release()
                    cap = None
                idx = (idx + 1) % len(cameras)
            elif key == ord("p"):
                if cap is not None:
                    cap.release()
                    cap = None
                idx = (idx - 1) % len(cameras)
            elif key == ord("f"):
                fullscreen = not fullscreen
                cv2.setWindowProperty(
                    win,
                    cv2.WND_PROP_FULLSCREEN,
                    cv2.WINDOW_FULLSCREEN if fullscreen else cv2.WINDOW_NORMAL,
                )
    finally:
        if cap is not None:
            cap.release()
        cv2.destroyAllWindows()


if __name__ == "__main__":
    main()
