"""Decoupled shared inference scheduler separating capture from AI inference.

Camera capture threads call ``submit_frame(...)`` and return immediately without
blocking on the model lock. A single background scheduler thread selects the
freshest un-processed frame across active cameras (fair round-robin with
per-camera minimum interval), runs ``detector.predict(...)``, records timing
metrics, and invokes ``on_result(...)``.
"""

from __future__ import annotations

import threading
import time
from collections import deque
from dataclasses import dataclass
from typing import Any, Callable

import numpy as np


@dataclass
class _PendingFrame:
    cam: dict[str, Any]
    frame: np.ndarray
    submitted_at: float
    demo_detections: list[dict[str, Any]] | None = None


ResultCallback = Callable[[dict[str, Any], np.ndarray, list[dict[str, Any]], str, float], None]


class InferenceScheduler:
    """Fair single-worker inference scheduler with live latency/age metrics."""

    def __init__(
        self,
        detector: Any,
        on_result: ResultCallback,
        target_fps_per_cam: float = 5.0,
    ) -> None:
        self.detector = detector
        self.on_result = on_result
        self.min_interval = 1.0 / max(0.5, float(target_fps_per_cam))

        self._lock = threading.Lock()
        self._cond = threading.Condition(self._lock)
        self._latest: dict[str, _PendingFrame] = {}
        self._last_run: dict[str, float] = {}
        self._order: deque[str] = deque()
        self._stop = threading.Event()
        self._thread: threading.Thread | None = None

        # Baseline metrics (rolling window of last 100 inferences)
        self._inf_ms_samples: deque[float] = deque(maxlen=100)
        self._age_ms_samples: deque[float] = deque(maxlen=100)
        self.inferences_total = 0

    def start(self) -> None:
        with self._lock:
            if self._thread is not None and self._thread.is_alive():
                return
            self._stop.clear()
            self._thread = threading.Thread(target=self._loop, daemon=True, name="inference-scheduler")
            self._thread.start()

    def stop(self, timeout: float = 2.0) -> None:
        self._stop.set()
        with self._cond:
            self._cond.notify_all()
        if self._thread is not None:
            self._thread.join(timeout=timeout)
            self._thread = None

    def submit_frame(
        self,
        cam: dict[str, Any],
        frame: np.ndarray,
        demo_detections: list[dict[str, Any]] | None = None,
    ) -> None:
        """Non-blocking: overwrite latest frame for ``cam['id']``."""
        cam_id = cam["id"]
        now = time.monotonic()
        with self._cond:
            is_new = cam_id not in self._latest
            self._latest[cam_id] = _PendingFrame(
                cam=cam,
                frame=frame,
                submitted_at=now,
                demo_detections=demo_detections,
            )
            if is_new:
                self._order.append(cam_id)
            self._cond.notify()

    def metrics(self) -> dict[str, Any]:
        with self._lock:
            avg_inf = sum(self._inf_ms_samples) / len(self._inf_ms_samples) if self._inf_ms_samples else 0.0
            avg_age = sum(self._age_ms_samples) / len(self._age_ms_samples) if self._age_ms_samples else 0.0
            return {
                "inferences_total": self.inferences_total,
                "pending_cameras": len(self._latest),
                "avg_inference_ms": round(avg_inf, 2),
                "avg_queue_age_ms": round(avg_age, 2),
                "target_fps_per_cam": round(1.0 / self.min_interval, 2),
            }

    def _pick_next(self) -> _PendingFrame | None:
        now = time.monotonic()
        for _ in range(len(self._order)):
            cam_id = self._order.popleft()
            pending = self._latest.get(cam_id)
            if pending is None:
                continue
            last_t = self._last_run.get(cam_id, 0.0)
            if (now - last_t) >= self.min_interval:
                self._latest.pop(cam_id, None)
                self._last_run[cam_id] = now
                return pending
            # Not due yet; move to back
            self._order.append(cam_id)
        return None

    def _loop(self) -> None:
        while not self._stop.is_set():
            with self._cond:
                item = self._pick_next()
                if item is None:
                    self._cond.wait(timeout=0.05)
                    continue

            age_ms = (time.monotonic() - item.submitted_at) * 1000.0
            t0 = time.perf_counter()
            try:
                annotated, detections, _, mode = self.detector.predict(
                    item.frame,
                    demo_detections=item.demo_detections,
                    required_ppe=item.cam.get("required_ppe"),
                )
            except Exception:
                continue
            inf_ms = (time.perf_counter() - t0) * 1000.0

            with self._lock:
                self._inf_ms_samples.append(inf_ms)
                self._age_ms_samples.append(age_ms)
                self.inferences_total += 1

            try:
                self.on_result(item.cam, annotated, detections, mode, inf_ms)
            except Exception:
                pass
