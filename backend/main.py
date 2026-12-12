"""FastAPI entrypoint for HINCOL AI Smart PPE Monitoring."""

from __future__ import annotations

import base64
import csv
import io
import os
import tempfile
import time
from contextlib import asynccontextmanager
from pathlib import Path
from typing import Annotated, Any

from dotenv import load_dotenv

load_dotenv()
_rtsp_transport = os.getenv("RTSP_TRANSPORT", "tcp").strip().lower() or "tcp"
os.environ.setdefault(
    "OPENCV_FFMPEG_CAPTURE_OPTIONS",
    f"rtsp_transport;{_rtsp_transport}|fflags;nobuffer|flags;low_delay|max_delay;500000|stimeout;10000000",
)
os.environ.setdefault("OPENCV_LOG_LEVEL", "ERROR")
os.environ.setdefault("OPENCV_FFMPEG_LOGLEVEL", "-8")

import cv2
import numpy as np

from fastapi import FastAPI, File, HTTPException, Query, Request, UploadFile
from fastapi.middleware.cors import CORSMiddleware
from fastapi.responses import FileResponse, HTMLResponse, Response, StreamingResponse
from fastapi.staticfiles import StaticFiles
from pydantic import BaseModel, Field

from backend import database
from backend.camera_manager import CameraManager
from backend.detector import ALL_PPE_TYPES, PPEDetector, summarize_detections

APP_START_TIME = time.monotonic()
detector = PPEDetector()
camera_manager = CameraManager(detector)


@asynccontextmanager
async def lifespan(_app: FastAPI):
    database.init_db()
    camera_manager.load_config()
    camera_manager.start_enabled()
    try:
        yield
    finally:
        camera_manager.stop_all()


app = FastAPI(title="HINCOL AI PPE Monitor", version="2.0.0", lifespan=lifespan)
cors_origins = [o.strip() for o in os.getenv("CORS_ORIGINS", "*").split(",") if o.strip()]
app.add_middleware(
    CORSMiddleware,
    allow_origins=cors_origins or ["*"],
    allow_credentials=False,
    allow_methods=["*"],
    allow_headers=["*"],
)

API_KEY = os.getenv("API_KEY", "").strip()


@app.middleware("http")
async def optional_api_key_auth(request: Request, call_next):
    """Enforce X-API-Key (or ?api_key=) on /api/* when API_KEY is configured in .env."""
    if API_KEY and request.url.path.startswith("/api/") and request.url.path != "/api/health":
        provided = request.headers.get("X-API-Key") or request.query_params.get("api_key")
        if provided != API_KEY:
            return Response(content='{"detail":"Invalid or missing API key"}', status_code=401, media_type="application/json")
    return await call_next(request)
FRONTEND_DIST = Path("frontend/dist")
if (FRONTEND_DIST / "assets").exists():
    app.mount("/assets", StaticFiles(directory=str(FRONTEND_DIST / "assets")), name="assets")


class CameraCreate(BaseModel):
    id: str = Field(..., min_length=2, max_length=32, pattern=r"^[A-Za-z0-9_-]+$")
    name: str = Field(..., min_length=2, max_length=80)
    location: str = Field(default="Factory Floor", max_length=80)
    source: str = Field(..., min_length=1, max_length=400)
    enabled: bool = True
    required_ppe: list[str] = Field(default_factory=lambda: ["Helmet", "Safety jacket", "Safety shoes"])


class CameraUpdate(BaseModel):
    name: str | None = Field(default=None, min_length=2, max_length=80)
    location: str | None = Field(default=None, max_length=80)
    source: str | None = Field(default=None, min_length=1, max_length=400)
    enabled: bool | None = None
    required_ppe: list[str] | None = None


class CameraToggle(BaseModel):
    enabled: bool


class EventUpdate(BaseModel):
    status: str = Field(..., description="OPEN, ACKNOWLEDGED, or RESOLVED")
    acknowledged_by: str | None = Field(default=None, max_length=80)
    notes: str | None = Field(default=None, max_length=500)


class SettingsUpdate(BaseModel):
    confidence: float | None = Field(default=None, ge=0.1, le=0.95)
    allow_demo_detector: bool | None = None
    frame_skip: int | None = Field(default=None, ge=1, le=60)
    cooldown_seconds: int | None = Field(default=None, ge=1, le=3600)
    rtsp_transport: str | None = Field(default=None, pattern=r"^(udp|tcp)$")


@app.get("/", response_class=HTMLResponse)
def home():
    index_file = FRONTEND_DIST / "index.html"
    if index_file.exists():
        return FileResponse(index_file)
    return HTMLResponse(
        "<h3>Frontend not built yet.</h3><p>Run <code>cd frontend; bun run dev</code> or <code>bun run build</code>.</p>"
    )


@app.get("/api/metrics")
def metrics():
    return camera_manager.get_metrics()


@app.get("/api/health")
def health():
    cams = camera_manager.list_cameras()
    db_ok = True
    try:
        with database.db_session() as con:
            con.execute("SELECT 1").fetchone()
    except Exception:
        db_ok = False
    return {
        "status": "ok" if db_ok else "degraded",
        "version": app.version,
        "uptime_seconds": round(time.monotonic() - APP_START_TIME, 1),
        "database_ok": db_ok,
        "model_ready": detector.ready,
        "detector_mode": detector.mode,
        "allow_demo_detector": detector.allow_demo_detector,
        "model_path": detector.model_path,
        "confidence": round(detector.confidence, 2),
        "frame_skip": camera_manager.frame_skip,
        "cooldown_seconds": camera_manager.cooldown_seconds,
        "rtsp_transport": camera_manager.rtsp_transport,
        "camera_count": len(cams),
        "online_cameras": sum(1 for c in cams if c["status"] == "ONLINE"),
        "offline_cameras": sum(1 for c in cams if c["status"] in ("OFFLINE", "RECONNECTING")),
        "disabled_cameras": sum(1 for c in cams if c["status"] == "DISABLED"),
        "supported_ppe": list(ALL_PPE_TYPES),
    }


@app.post("/api/settings")
def update_settings(payload: SettingsUpdate):
    if payload.frame_skip is not None:
        camera_manager.frame_skip = payload.frame_skip
    if payload.cooldown_seconds is not None:
        camera_manager.cooldown_seconds = payload.cooldown_seconds
    if payload.rtsp_transport is not None:
        camera_manager.rtsp_transport = payload.rtsp_transport
    det_status = detector.configure(
        confidence=payload.confidence,
        allow_demo_detector=payload.allow_demo_detector,
    )
    return {
        **det_status,
        "frame_skip": camera_manager.frame_skip,
        "cooldown_seconds": camera_manager.cooldown_seconds,
        "rtsp_transport": camera_manager.rtsp_transport,
    }


@app.post("/api/model/reload")
def reload_model():
    loaded = detector.load_model()
    return {"loaded": loaded, **detector.status()}


@app.get("/api/cameras")
def list_cameras():
    return camera_manager.list_cameras(mask_secrets=True)


@app.post("/api/cameras", status_code=201)
def create_camera(payload: CameraCreate):
    try:
        return camera_manager.add_camera(payload.model_dump())
    except ValueError as exc:
        raise HTTPException(409, str(exc)) from exc


@app.put("/api/cameras/{camera_id}")
def update_camera(camera_id: str, payload: CameraUpdate):
    updated = camera_manager.update_camera(camera_id, payload.model_dump())
    if not updated:
        raise HTTPException(404, "Camera not found")
    return updated


@app.post("/api/cameras/{camera_id}/toggle")
def toggle_camera(camera_id: str, payload: CameraToggle):
    updated = camera_manager.toggle_camera(camera_id, payload.enabled)
    if not updated:
        raise HTTPException(404, "Camera not found")
    return updated


@app.delete("/api/cameras/{camera_id}")
def delete_camera(camera_id: str):
    if not camera_manager.delete_camera(camera_id):
        raise HTTPException(404, "Camera not found")
    return {"deleted": True, "id": camera_id}


@app.post("/api/cameras/{camera_id}/test")
def test_camera_signal(camera_id: str):
    result = camera_manager.test_camera_signal(camera_id)
    if result is None:
        raise HTTPException(404, "Camera not found")
    return result


@app.get("/api/cameras/{camera_id}/signal")
def camera_signal_status(camera_id: str):
    cam = camera_manager.get_camera(camera_id)
    if not cam:
        raise HTTPException(404, "Camera not found")
    return cam


@app.get("/api/cameras/{camera_id}/snapshot")
def camera_snapshot(camera_id: str):
    cam = camera_manager.get_camera(camera_id)
    if not cam:
        raise HTTPException(404, "Camera not found")
    frame = camera_manager.latest_frames.get(camera_id)
    if not frame:
        raise HTTPException(503, "Camera frame not available yet")
    return Response(content=frame, media_type="image/jpeg", headers={"Cache-Control": "no-store"})


@app.get("/api/stream/{camera_id}")
def stream(camera_id: str):
    if not camera_manager.get_camera(camera_id):
        raise HTTPException(404, "Camera not found")

    def generate():
        last_seq = -1
        while camera_manager.is_camera_enabled(camera_id):
            frame, seq = camera_manager.wait_for_frame(camera_id, last_seq, timeout=1.0)
            if frame:
                last_seq = seq
                yield b"--frame\r\nContent-Type: image/jpeg\r\n\r\n" + frame + b"\r\n"
            elif not camera_manager.get_camera(camera_id):
                break

    return StreamingResponse(
        generate(),
        media_type="multipart/x-mixed-replace; boundary=frame",
        headers={
            "Cache-Control": "no-store, no-cache, must-revalidate, max-age=0",
            "Pragma": "no-cache",
            "X-Accel-Buffering": "no",
        },
    )


@app.get("/api/stats")
def stats():
    return database.get_stats()


@app.get("/api/events")
def events(
    limit: Annotated[int, Query(ge=1, le=500)] = 100,
    offset: Annotated[int, Query(ge=0)] = 0,
    camera_id: str | None = None,
    violation: str | None = None,
    status: str | None = None,
    search: str | None = None,
):
    return database.get_events(
        limit=limit,
        offset=offset,
        camera_id=camera_id or None,
        violation=violation or None,
        status=status or None,
        search=search or None,
    )


@app.patch("/api/events/{event_id}")
def patch_event(event_id: int, payload: EventUpdate):
    try:
        updated = database.update_event_status(
            event_id=event_id,
            status=payload.status,
            acknowledged_by=payload.acknowledged_by,
            notes=payload.notes,
        )
    except ValueError as exc:
        raise HTTPException(400, str(exc)) from exc
    if not updated:
        raise HTTPException(404, "Event not found")
    return updated


@app.delete("/api/events/{event_id}")
def remove_event(event_id: int):
    if not database.delete_event(event_id):
        raise HTTPException(404, "Event not found")
    return {"deleted": True, "id": event_id}


@app.post("/api/events/clear")
def clear_events(detection_mode: str | None = None):
    count = database.clear_events(detection_mode=detection_mode or None)
    return {"cleared": count}


@app.get("/api/evidence/{filename}")
def get_evidence(filename: str):
    safe_name = Path(filename).name
    if safe_name != filename:
        raise HTTPException(400, "Invalid filename")
    path = camera_manager.evidence_dir / safe_name
    if not path.exists() or not path.is_file():
        raise HTTPException(404, "Evidence image not found")
    return FileResponse(path, media_type="image/jpeg")


@app.get("/api/samples")
def list_samples():
    samples_dir = Path("data/samples")
    if not samples_dir.exists():
        return []
    files = []
    for p in sorted(samples_dir.iterdir()):
        if p.is_file() and p.suffix.lower() in (".jpg", ".jpeg", ".png", ".mp4", ".avi"):
            files.append({
                "name": p.name,
                "kind": "image" if p.suffix.lower() in (".jpg", ".jpeg", ".png") else "video",
                "size_bytes": p.stat().st_size,
                "path": f"data/samples/{p.name}",
            })
    return files


@app.get("/api/samples/{filename}")
def get_sample_file(filename: str):
    safe_name = Path(filename).name
    if safe_name != filename:
        raise HTTPException(400, "Invalid filename")
    path = Path("data/samples") / safe_name
    if not path.exists() or not path.is_file():
        raise HTTPException(404, "Sample file not found")
    media_type = "video/mp4" if path.suffix.lower() == ".mp4" else "image/jpeg"
    return FileResponse(path, media_type=media_type)


@app.post("/api/test-image")
def test_image(
    file: UploadFile = File(...),
    log_violations: Annotated[bool, Query()] = False,
):
    content = file.file.read()
    arr = np.frombuffer(content, np.uint8)
    frame = cv2.imdecode(arr, cv2.IMREAD_COLOR)
    if frame is None:
        raise HTTPException(400, "Please upload a valid image (JPG/PNG)")
    if detector.mode == "UNCONFIGURED":
        raise HTTPException(503, "AI model is not installed and demo fallback is disabled. Add models/ppe_best.pt first.")

    annotated, detections, _, mode = detector.predict(frame)
    ok, encoded = cv2.imencode(".jpg", annotated, [int(cv2.IMWRITE_JPEG_QUALITY), 88])
    if not ok:
        raise HTTPException(500, "Failed to encode annotated image")

    logged_ids: list[int] = []
    if log_violations:
        for det in detections:
            if det.get("violation"):
                camera_manager.evidence_dir.mkdir(parents=True, exist_ok=True)
                ev_path = camera_manager.evidence_dir / f"UPLOAD_{int(time.time() * 1000)}.jpg"
                cv2.imwrite(str(ev_path), annotated)
                ev_id = database.add_event(
                    camera_id="UPLOAD-IMG",
                    camera_name=file.filename or "Uploaded Image",
                    violation=det["violation"],
                    confidence=det["confidence"],
                    evidence_path=str(ev_path),
                    detection_mode=mode,
                    bbox=det.get("bbox"),
                )
                logged_ids.append(ev_id)

    return {
        "mode": mode,
        "summary": summarize_detections(detections),
        "detections": detections,
        "logged_event_ids": logged_ids,
        "image_base64": base64.b64encode(encoded).decode("ascii"),
    }


@app.post("/api/test-video")
def test_video(
    file: UploadFile = File(...),
    sample_stride: Annotated[int, Query(ge=1, le=120)] = 15,
    max_frames: Annotated[int, Query(ge=1, le=30)] = 12,
    log_violations: Annotated[bool, Query()] = False,
):
    if detector.mode == "UNCONFIGURED":
        raise HTTPException(503, "AI model is not installed and demo fallback is disabled.")

    suffix = Path(file.filename or "clip.mp4").suffix or ".mp4"
    content = file.file.read()
    with tempfile.NamedTemporaryFile(delete=False, suffix=suffix) as tmp:
        tmp.write(content)
        tmp_path = Path(tmp.name)

    try:
        cap = cv2.VideoCapture(str(tmp_path))
        if not cap.isOpened():
            raise HTTPException(400, "Could not open uploaded video file")

        fps = cap.get(cv2.CAP_PROP_FPS) or 15.0
        total_frames = int(cap.get(cv2.CAP_PROP_FRAME_COUNT) or 0)
        sampled_results: list[dict[str, Any]] = []
        violation_counts: dict[str, int] = {}
        logged_ids: list[int] = []

        frame_idx = 0
        while len(sampled_results) < max_frames:
            ok, frame = cap.read()
            if not ok:
                break
            if frame_idx % sample_stride == 0:
                annotated, detections, _, mode = detector.predict(frame)
                summary = summarize_detections(detections)
                for v in summary["violation_types"]:
                    violation_counts[v] = violation_counts.get(v, 0) + 1
                ok_jpg, encoded = cv2.imencode(".jpg", annotated, [int(cv2.IMWRITE_JPEG_QUALITY), 80])
                b64 = base64.b64encode(encoded).decode("ascii") if ok_jpg else ""
                sampled_results.append({
                    "frame_index": frame_idx,
                    "timestamp_sec": round(frame_idx / max(fps, 1.0), 2),
                    "mode": mode,
                    "summary": summary,
                    "detections": detections,
                    "image_base64": b64,
                })
                if log_violations:
                    for det in detections:
                        if det.get("violation"):
                            camera_manager.evidence_dir.mkdir(parents=True, exist_ok=True)
                            ev_path = camera_manager.evidence_dir / f"VID_{frame_idx}_{int(time.time() * 1000)}.jpg"
                            cv2.imwrite(str(ev_path), annotated)
                            ev_id = database.add_event(
                                camera_id="UPLOAD-VID",
                                camera_name=file.filename or "Uploaded Video",
                                violation=det["violation"],
                                confidence=det["confidence"],
                                evidence_path=str(ev_path),
                                detection_mode=mode,
                                bbox=det.get("bbox"),
                            )
                            logged_ids.append(ev_id)
            frame_idx += 1
        cap.release()
    finally:
        tmp_path.unlink(missing_ok=True)

    return {
        "filename": file.filename,
        "total_frames": total_frames,
        "fps": round(fps, 2),
        "sampled_count": len(sampled_results),
        "mode": detector.mode,
        "violation_counts": violation_counts,
        "logged_event_ids": logged_ids,
        "frames": sampled_results,
    }


@app.get("/api/report.csv")
def report_csv(
    camera_id: str | None = None,
    violation: str | None = None,
    status: str | None = None,
):
    rows = database.get_events(
        limit=500,
        camera_id=camera_id or None,
        violation=violation or None,
        status=status or None,
    )
    buf = io.StringIO()
    fields = [
        "id",
        "camera_id",
        "camera_name",
        "violation",
        "confidence",
        "status",
        "detection_mode",
        "acknowledged_by",
        "acknowledged_at",
        "notes",
        "created_at",
    ]
    writer = csv.DictWriter(buf, fieldnames=fields)
    writer.writeheader()
    for row in rows:
        writer.writerow({k: row.get(k) for k in fields})
    return Response(
        buf.getvalue(),
        media_type="text/csv",
        headers={"Content-Disposition": "attachment; filename=hincol_ppe_report.csv"},
    )
