"""Thread-safe camera configuration, capture workers, and live MJPEG frame store."""

from __future__ import annotations

import json
import os
import re
import threading
import time
from collections import defaultdict
from datetime import datetime, timezone
from pathlib import Path
from typing import Any

import cv2
import numpy as np

# Default to UDP RTSP transport (can override via RTSP_TRANSPORT=tcp in .env)
_rtsp_transport = os.getenv("RTSP_TRANSPORT", "tcp").strip().lower() or "tcp"
os.environ["OPENCV_FFMPEG_CAPTURE_OPTIONS"] = (
    f"rtsp_transport;{_rtsp_transport}|fflags;nobuffer|flags;low_delay|max_delay;500000|stimeout;10000000"
)
os.environ.setdefault("OPENCV_LOG_LEVEL", "ERROR")
os.environ.setdefault("OPENCV_FFMPEG_LOGLEVEL", "-8")

from backend import database
from backend.demo import parse_demo_scene, render_demo_frame, sleep_frame_interval
from backend.detector import ALL_PPE_TYPES, PPEDetector, summarize_detections
from backend.inference_scheduler import InferenceScheduler
from backend.tracker import ViolationTracker

_RTSP_CREDS_RE = re.compile(r"^([a-zA-Z]+://)([^:/\s]+):([^\s]+)@([^/\s]+)(/.*)?$")


def mask_source(source: str) -> str:
    src = str(source or "").strip()
    if not src:
        return ""
    return _RTSP_CREDS_RE.sub(r"\1***:***@\4\5", src)


def _encode_rtsp_userinfo(source: str) -> str:
    """Percent-encode special characters like '@' or '#' in RTSP user:pass credentials."""
    m = _RTSP_CREDS_RE.match(source.strip())
    if not m:
        return source
    scheme, user, pwd, host, rest = m.groups()
    # Only encode if raw characters like '@' or '#' are present inside password
    if any(ch in pwd for ch in ("@", "#", ":")):
        import urllib.parse
        pwd = urllib.parse.quote(pwd, safe="")
    return f"{scheme}{user}:{pwd}@{host}{rest or ''}"


def _source_type(source: str) -> str:
    src = str(source or "").strip()
    if src.startswith("demo://"):
        return "demo"
    if src.isdigit():
        return "webcam"
    if src.lower().startswith(("rtsp://", "http://", "https://")):
        return "stream"
    return "video_file"


def _source_value(value: str) -> int | str:
    return int(value) if str(value).isdigit() else value


class CameraManager:
    """Manages cameras.json persistence and per-camera background capture/inference workers."""

    def __init__(self, detector: PPEDetector) -> None:
        self.detector = detector
        self._lock = threading.RLock()
        self.config_path = Path(os.getenv("CAMERA_CONFIG", "cameras.json"))
        self.frame_skip = max(1, int(os.getenv("FRAME_SKIP", "5")))
        self.cooldown_seconds = max(1, int(os.getenv("ALERT_COOLDOWN_SECONDS", "60")))
        self.evidence_dir = Path(os.getenv("EVIDENCE_DIR", "data/evidence"))
        self.rtsp_transport = os.getenv("RTSP_TRANSPORT", "udp").strip().lower() or "udp"

        self.cameras: list[dict[str, Any]] = []
        self.latest_frames: dict[str, bytes] = {}
        self.frame_seqs: dict[str, int] = {}
        self._frame_conds: dict[str, threading.Condition] = {}
        self.camera_metrics: dict[str, dict[str, Any]] = {}
        self._worker_stops: dict[str, threading.Event] = {}
        self._worker_threads: dict[str, threading.Thread] = {}
        self._last_alert: dict[str, float] = defaultdict(float)
        self._confirm_hits = max(1, int(os.getenv("CONFIRM_HITS", "3")))
        self._trackers: dict[str, ViolationTracker] = {}
        self._latest_detections: dict[str, list[dict[str, Any]]] = {}
        self._scheduler = InferenceScheduler(
            detector=detector,
            on_result=self._on_inference_result,
            target_fps_per_cam=float(os.getenv("TARGET_INFERENCE_FPS", "5.0")),
        )

        self.load_config()

    def load_config(self) -> None:
        with self._lock:
            target = self.config_path
            if not target.exists() and Path("cameras.example.json").exists():
                target = Path("cameras.example.json")
            if target.exists():
                raw = json.loads(target.read_text(encoding="utf-8"))
                self.cameras = [self._normalize_camera(c) for c in raw.get("cameras", [])]
            else:
                self.cameras = []

    def _normalize_camera(self, cam: dict[str, Any]) -> dict[str, Any]:
        req = cam.get("required_ppe")
        if not isinstance(req, list) or not req:
            req = list(ALL_PPE_TYPES[:3])
        return {
            "id": str(cam["id"]).strip(),
            "name": str(cam["name"]).strip(),
            "location": str(cam.get("location", "Factory Floor")).strip(),
            "source": str(cam.get("source", "")).strip(),
            "enabled": bool(cam.get("enabled", True)),
            "required_ppe": [str(x).strip() for x in req if str(x).strip()],
        }

    def _save_config(self) -> None:
        self.config_path.parent.mkdir(parents=True, exist_ok=True)
        payload = {"cameras": self.cameras}
        self.config_path.write_text(json.dumps(payload, indent=2) + "\n", encoding="utf-8")

    def start_enabled(self) -> None:
        self._scheduler.start()
        with self._lock:
            enabled_cams = [cam for cam in self.cameras if cam.get("enabled")]
            for i, cam in enumerate(enabled_cams):
                if i > 0:
                    time.sleep(1.0)
                self._start_worker(cam)

    def stop_all(self) -> None:
        with self._lock:
            cam_ids = list(self._worker_stops.keys())
        for cid in cam_ids:
            self._stop_worker(cid)
        self._scheduler.stop()

    def _on_inference_result(
        self,
        cam: dict[str, Any],
        annotated: Any,
        detections: list[dict[str, Any]],
        mode: str,
        inf_ms: float,
    ) -> None:
        cam_id = cam["id"]
        with self._lock:
            self._latest_detections[cam_id] = detections
        self._record_violations(cam, annotated, detections, mode)

    def get_metrics(self) -> dict[str, Any]:
        return {
            "scheduler": self._scheduler.metrics(),
            "cameras": dict(self.camera_metrics),
        }

    def _get_cond(self, cam_id: str) -> threading.Condition:
        with self._lock:
            cond = self._frame_conds.get(cam_id)
            if cond is None:
                cond = threading.Condition()
                self._frame_conds[cam_id] = cond
            return cond

    def _publish_frame(self, cam_id: str, jpg_bytes: bytes) -> None:
        cond = self._get_cond(cam_id)
        with cond:
            self.latest_frames[cam_id] = jpg_bytes
            self.frame_seqs[cam_id] = self.frame_seqs.get(cam_id, 0) + 1
            cond.notify_all()

    def _render_status_frame(self, cam: dict[str, Any], status: str, detail: str | None = None) -> bytes | None:
        img = np.zeros((360, 640, 3), dtype=np.uint8)
        img[:] = (26, 36, 52)
        cv2.rectangle(img, (0, 0), (640, 44), (18, 26, 38), -1)
        color = (45, 175, 255) if status in ("STARTING", "RECONNECTING") else (60, 72, 225)
        if status == "DISABLED":
            color = (140, 150, 165)
        cv2.circle(img, (24, 22), 6, color, -1)
        cv2.putText(img, f"{cam['id']} - {cam['name']}"[:48], (40, 28), cv2.FONT_HERSHEY_SIMPLEX, 0.6, (235, 240, 248), 1, cv2.LINE_AA)
        cv2.putText(img, f"SIGNAL: {status}", (40, 165), cv2.FONT_HERSHEY_SIMPLEX, 0.95, color, 2, cv2.LINE_AA)
        msg = (detail or "Waiting for camera video frames...")[:68]
        cv2.putText(img, msg, (40, 205), cv2.FONT_HERSHEY_SIMPLEX, 0.55, (190, 202, 218), 1, cv2.LINE_AA)
        cv2.putText(img, f"Source type: {_source_type(cam.get('source', ''))}", (40, 240), cv2.FONT_HERSHEY_SIMPLEX, 0.5, (140, 155, 175), 1, cv2.LINE_AA)
        ok, jpg = cv2.imencode(".jpg", img, [int(cv2.IMWRITE_JPEG_QUALITY), 80])
        return jpg.tobytes() if ok else None

    def wait_for_frame(self, cam_id: str, last_seq: int, timeout: float = 1.0) -> tuple[bytes | None, int]:
        cond = self._get_cond(cam_id)
        with cond:
            cur_seq = self.frame_seqs.get(cam_id, 0)
            if cur_seq == last_seq:
                cond.wait(timeout=timeout)
                cur_seq = self.frame_seqs.get(cam_id, 0)
            return self.latest_frames.get(cam_id), cur_seq

    def is_camera_enabled(self, cam_id: str) -> bool:
        with self._lock:
            return any(c["id"] == cam_id and c.get("enabled") for c in self.cameras)

    def _start_worker(self, cam: dict[str, Any]) -> None:
        cid = cam["id"]
        self._stop_worker(cid)
        stop_ev = threading.Event()
        self._worker_stops[cid] = stop_ev
        self.camera_metrics[cid] = {
            "status": "STARTING",
            "signal_ok": False,
            "fps": 0.0,
            "frames_processed": 0,
            "last_frame_at": None,
            "last_error": None,
            "last_detections_count": 0,
            "person_count": 0,
            "violation_count": 0,
            "active_violations": [],
            "resolution": None,
            "detection_mode": self.detector.mode,
        }
        status_jpg = self._render_status_frame(cam, "STARTING", "Connecting to video source...")
        if status_jpg:
            self._publish_frame(cid, status_jpg)
        t = threading.Thread(target=self._camera_worker, args=(dict(cam), stop_ev), daemon=True)
        self._worker_threads[cid] = t
        t.start()

    def _stop_worker(self, cam_id: str) -> None:
        stop_ev = self._worker_stops.pop(cam_id, None)
        thread = self._worker_threads.pop(cam_id, None)
        if stop_ev:
            stop_ev.set()
        cond = self._frame_conds.get(cam_id)
        if cond:
            with cond:
                cond.notify_all()
        if thread and thread.is_alive() and thread is not threading.current_thread():
            thread.join(timeout=1.5)
        self.latest_frames.pop(cam_id, None)
        self.frame_seqs.pop(cam_id, None)
        if cam_id in self.camera_metrics:
            self.camera_metrics[cam_id]["status"] = "DISABLED"
            self.camera_metrics[cam_id]["signal_ok"] = False
            self.camera_metrics[cam_id]["fps"] = 0.0

    def list_cameras(self, mask_secrets: bool = True) -> list[dict[str, Any]]:
        with self._lock:
            items: list[dict[str, Any]] = []
            for cam in self.cameras:
                cid = cam["id"]
                metrics = self.camera_metrics.get(cid, {})
                default_status = "DISABLED" if not cam.get("enabled") else "STARTING"
                items.append({
                    **cam,
                    "source": mask_source(cam.get("source", "")) if mask_secrets else cam.get("source", ""),
                    "source_type": _source_type(cam.get("source", "")),
                    "status": metrics.get("status", default_status),
                    "signal_ok": bool(metrics.get("signal_ok", False)),
                    "fps": metrics.get("fps", 0.0),
                    "frames_processed": metrics.get("frames_processed", 0),
                    "frame_seq": self.frame_seqs.get(cid, 0),
                    "last_frame_at": metrics.get("last_frame_at"),
                    "last_error": metrics.get("last_error"),
                    "last_detections_count": metrics.get("last_detections_count", 0),
                    "person_count": metrics.get("person_count", 0),
                    "violation_count": metrics.get("violation_count", 0),
                    "active_violations": metrics.get("active_violations", []),
                    "resolution": metrics.get("resolution"),
                    "detection_mode": metrics.get("detection_mode", self.detector.mode),
                })
            return items

    def get_camera(self, cam_id: str) -> dict[str, Any] | None:
        for cam in self.list_cameras(mask_secrets=True):
            if cam["id"] == cam_id:
                return cam
        return None

    def add_camera(self, payload: dict[str, Any]) -> dict[str, Any]:
        with self._lock:
            cam = self._normalize_camera(payload)
            if any(c["id"] == cam["id"] for c in self.cameras):
                raise ValueError(f"Camera ID '{cam['id']}' already exists")
            self.cameras.append(cam)
            self._save_config()
            if cam["enabled"]:
                self._start_worker(cam)
            return self.get_camera(cam["id"])  # type: ignore[return-value]

    def update_camera(self, cam_id: str, updates: dict[str, Any]) -> dict[str, Any] | None:
        with self._lock:
            idx = next((i for i, c in enumerate(self.cameras) if c["id"] == cam_id), None)
            if idx is None:
                return None
            merged = {**self.cameras[idx], **{k: v for k, v in updates.items() if v is not None}, "id": cam_id}
            # Preserve existing secret source if UI submitted masked placeholder
            if isinstance(updates.get("source"), str) and "***:***" in updates["source"]:
                merged["source"] = self.cameras[idx]["source"]
            cam = self._normalize_camera(merged)
            self.cameras[idx] = cam
            self._save_config()
            if cam["enabled"]:
                self._start_worker(cam)
            else:
                self._stop_worker(cam_id)
            return self.get_camera(cam_id)

    def delete_camera(self, cam_id: str) -> bool:
        with self._lock:
            idx = next((i for i, c in enumerate(self.cameras) if c["id"] == cam_id), None)
            if idx is None:
                return False
            self._stop_worker(cam_id)
            self.cameras.pop(idx)
            self.camera_metrics.pop(cam_id, None)
            self._save_config()
            return True

    def toggle_camera(self, cam_id: str, enabled: bool) -> dict[str, Any] | None:
        return self.update_camera(cam_id, {"enabled": enabled})

    def test_camera_signal(self, cam_id: str) -> dict[str, Any] | None:
        with self._lock:
            raw_cam = next((dict(c) for c in self.cameras if c["id"] == cam_id), None)
        if not raw_cam:
            return None

        source = raw_cam.get("source", "")
        src_type = _source_type(source)
        t0 = time.monotonic()

        if src_type == "demo":
            scene = parse_demo_scene(source) or "gate"
            frame, _ = render_demo_frame(scene=scene, frame_idx=0, cam_label=raw_cam["name"])
            h, w = frame.shape[:2]
            return {
                "ok": True,
                "camera_id": cam_id,
                "source_type": src_type,
                "transport": "synthetic",
                "resolution": f"{w}x{h}",
                "latency_ms": round((time.monotonic() - t0) * 1000, 1),
                "error": None,
            }

        if src_type == "video_file":
            p = Path(source)
            if not p.exists():
                return {
                    "ok": False,
                    "camera_id": cam_id,
                    "source_type": src_type,
                    "transport": "file",
                    "resolution": None,
                    "latency_ms": round((time.monotonic() - t0) * 1000, 1),
                    "error": f"Video file not found: {source}",
                }

        transports = [self.rtsp_transport, "tcp" if self.rtsp_transport != "tcp" else "udp"] if src_type == "stream" else ["local"]
        last_err = "Unable to open video source"
        for tr in transports:
            cap = None
            try:
                if src_type == "stream":
                    os.environ["OPENCV_FFMPEG_CAPTURE_OPTIONS"] = f"rtsp_transport;{tr}|stimeout;5000000"
                    cap = cv2.VideoCapture()
                    cap.setExceptionMode(False)
                    cap.open(
                        _encode_rtsp_userinfo(source),
                        cv2.CAP_FFMPEG,
                        [cv2.CAP_PROP_OPEN_TIMEOUT_MSEC, 5000, cv2.CAP_PROP_READ_TIMEOUT_MSEC, 5000],
                    )
                else:
                    cap = cv2.VideoCapture(_source_value(source))
                if cap.isOpened():
                    ok, frame = cap.read()
                    if ok and frame is not None:
                        h, w = frame.shape[:2]
                        return {
                            "ok": True,
                            "camera_id": cam_id,
                            "source_type": src_type,
                            "transport": tr,
                            "resolution": f"{w}x{h}",
                            "latency_ms": round((time.monotonic() - t0) * 1000, 1),
                            "error": None,
                        }
                    last_err = f"Opened ({tr}) but failed to decode frame"
                else:
                    last_err = f"Connection failed ({tr})"
            except Exception as exc:
                last_err = str(exc)
            finally:
                if cap is not None:
                    cap.release()

        return {
            "ok": False,
            "camera_id": cam_id,
            "source_type": src_type,
            "transport": transports[0],
            "resolution": None,
            "latency_ms": round((time.monotonic() - t0) * 1000, 1),
            "error": last_err,
        }

    def _record_violations(
        self,
        cam: dict[str, Any],
        annotated_frame: Any,
        detections: list[dict[str, Any]],
        mode: str,
    ) -> None:
        cam_id = cam["id"]
        now = time.time()
        with self._lock:
            tracker = self._trackers.get(cam_id)
            if tracker is None:
                tracker = ViolationTracker(confirm_hits=self._confirm_hits)
                self._trackers[cam_id] = tracker
        confirmed = tracker.update(detections, cooldown_seconds=self.cooldown_seconds)
        for det in confirmed:
            violation = det["violation"]
            track_id = det.get("track_id")
            self.evidence_dir.mkdir(parents=True, exist_ok=True)
            filename = f"{cam_id}_T{track_id}_{int(now * 1000)}.jpg"
            evidence_path = str(self.evidence_dir / filename)
            cv2.imwrite(evidence_path, annotated_frame)
            database.add_event(
                camera_id=cam_id,
                camera_name=cam["name"],
                violation=violation,
                confidence=det.get("confidence", 0.0),
                evidence_path=evidence_path,
                detection_mode=mode,
                bbox=det.get("bbox"),
            )

    def _camera_worker(self, cam: dict[str, Any], stop_ev: threading.Event) -> None:
        cam_id = cam["id"]
        source = cam.get("source", "")
        demo_scene = parse_demo_scene(source)
        src_type = _source_type(source)
        cap = None
        frame_count = 0
        consecutive_misses = 0
        reconnect_attempts = 0
        last_keep = 0.0
        min_interval = 1.0 / 10.0  # cap RTSP decode/inference at ~10 FPS per camera
        fps_t0 = time.monotonic()
        fps_frames = 0
        last_detections: list[dict[str, Any]] = []

        while not stop_ev.is_set():
            demo_dets = None
            if demo_scene is not None:
                frame, demo_dets = render_demo_frame(
                    scene=demo_scene,
                    frame_idx=frame_count,
                    cam_label=f"{cam_id} · {cam['name']}",
                )
                sleep_frame_interval(12.0)
            else:
                if cap is None or not cap.isOpened():
                    try:
                        if src_type == "video_file" and not Path(source).exists():
                            self._set_metric(cam_id, "OFFLINE", error=f"Video file not found: {source}", cam=cam)
                            stop_ev.wait(4.0)
                            continue
                        if src_type == "stream":
                            os.environ["OPENCV_FFMPEG_CAPTURE_OPTIONS"] = (
                                f"rtsp_transport;{self.rtsp_transport}|fflags;nobuffer|max_delay;500000|stimeout;10000000"
                            )
                            cap = cv2.VideoCapture()
                            cap.setExceptionMode(False)
                            cap.open(
                                _encode_rtsp_userinfo(source),
                                cv2.CAP_FFMPEG,
                                [
                                    cv2.CAP_PROP_OPEN_TIMEOUT_MSEC,
                                    10000,
                                    cv2.CAP_PROP_READ_TIMEOUT_MSEC,
                                    10000,
                                ],
                            )
                        else:
                            cap = cv2.VideoCapture(_source_value(source))
                            cap.set(cv2.CAP_PROP_BUFFERSIZE, 2)
                        if not cap.isOpened():
                            reconnect_attempts += 1
                            self._set_metric(cam_id, "OFFLINE", error="Unable to open video source", cam=cam)
                            stop_ev.wait(5.0)
                            continue
                        consecutive_misses = 0
                        reconnect_attempts = 0
                        print(f"[{cam_id}] Video source opened ({src_type})", flush=True)
                    except Exception as exc:
                        reconnect_attempts += 1
                        self._set_metric(cam_id, "OFFLINE", error=str(exc), cam=cam)
                        stop_ev.wait(5.0)
                        continue

                if src_type == "stream":
                    if not cap.grab():
                        if consecutive_misses < 20:
                            consecutive_misses += 1
                            stop_ev.wait(0.05)
                            continue
                        ok, frame = False, None
                    else:
                        now_t = time.monotonic()
                        if frame_count > 0 and (now_t - last_keep) < min_interval:
                            continue
                        ok, frame = cap.retrieve()
                        last_keep = now_t
                else:
                    ok, frame = cap.read()
                if not ok:
                    if src_type == "video_file":
                        # Loop sample/recorded MP4 smoothly
                        cap.set(cv2.CAP_PROP_POS_FRAMES, 0)
                        ok, frame = cap.read()
                    elif src_type == "stream" and consecutive_misses < 12:
                        consecutive_misses += 1
                        stop_ev.wait(0.1)
                        continue
                    if not ok:
                        print(f"[{cam_id}] Stream read interrupted, reconnecting...", flush=True)
                        self._set_metric(cam_id, "RECONNECTING", error="Stream read interrupted", cam=cam)
                        cap.release()
                        cap = None
                        consecutive_misses = 0
                        stop_ev.wait(2.0)
                        continue
                if frame_count == 0 and src_type == "stream" and frame is not None:
                    print(f"[{cam_id}] First frame received: {frame.shape[1]}x{frame.shape[0]}", flush=True)
                if src_type == "stream" and frame is not None and frame.shape[1] > 960:
                    scale = 960.0 / frame.shape[1]
                    frame = cv2.resize(frame, (960, int(frame.shape[0] * scale)), interpolation=cv2.INTER_AREA)
                consecutive_misses = 0
                if src_type == "video_file":
                    sleep_frame_interval(15.0)

            frame_count += 1
            fps_frames += 1

            mode = self.detector.mode
            try:
                if self.detector.mode != "UNCONFIGURED":
                    self._scheduler.submit_frame(cam, frame, demo_detections=demo_dets)
                    last_detections = self._latest_detections.get(cam_id, last_detections)
                    if last_detections:
                        from backend.demo import annotate_detections
                        draw_dets = (
                            [d for d in last_detections if d.get("violation")]
                            if mode == "YOLO_MODEL"
                            else (demo_dets or last_detections)
                        )
                        label = "YOLO MODEL (VIOLATIONS ONLY)" if mode == "YOLO_MODEL" else "DEMO SIMULATION"
                        frame = annotate_detections(frame, draw_dets, mode_label=label)
                elif self.detector.mode == "UNCONFIGURED":
                    cv2.putText(
                        frame,
                        "AI MODEL NOT CONFIGURED",
                        (20, 44),
                        cv2.FONT_HERSHEY_SIMPLEX,
                        0.85,
                        (0, 165, 255),
                        2,
                    )
            except Exception as exc:
                self._set_metric(cam_id, "RECONNECTING", error=f"Inference error: {exc}", cam=cam)
                stop_ev.wait(1.0)
                continue

            preview = frame
            fh, fw = frame.shape[:2]
            if fw > 960:
                scale = 960.0 / fw
                preview = cv2.resize(frame, (960, int(fh * scale)), interpolation=cv2.INTER_AREA)
            ok, jpg = cv2.imencode(".jpg", preview, [int(cv2.IMWRITE_JPEG_QUALITY), 75])
            if ok:
                self._publish_frame(cam_id, jpg.tobytes())

            elapsed = time.monotonic() - fps_t0
            fps_val = self.camera_metrics.get(cam_id, {}).get("fps", 0.0)
            if elapsed >= 1.5:
                fps_val = round(fps_frames / elapsed, 1)
                fps_t0 = time.monotonic()
                fps_frames = 0

            summary = summarize_detections(last_detections)
            fh, fw = frame.shape[:2]
            self.camera_metrics[cam_id] = {
                "status": "ONLINE",
                "signal_ok": True,
                "fps": fps_val,
                "frames_processed": frame_count,
                "last_frame_at": datetime.now(timezone.utc).isoformat(),
                "last_error": None,
                "last_detections_count": len(last_detections),
                "person_count": summary["person_count"],
                "violation_count": summary["violation_count"],
                "active_violations": summary["violation_types"],
                "resolution": f"{fw}x{fh}",
                "detection_mode": mode,
            }

        if cap is not None:
            cap.release()

    def _set_metric(
        self,
        cam_id: str,
        status: str,
        error: str | None = None,
        cam: dict[str, Any] | None = None,
    ) -> None:
        cur = self.camera_metrics.get(cam_id, {})
        cur["status"] = status
        cur["signal_ok"] = False
        cur["last_error"] = error
        cur["fps"] = 0.0
        self.camera_metrics[cam_id] = cur
        if cam is not None:
            status_jpg = self._render_status_frame(cam, status, error)
            if status_jpg:
                self._publish_frame(cam_id, status_jpg)
