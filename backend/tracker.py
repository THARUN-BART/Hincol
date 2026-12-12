"""Lightweight per-camera IoU tracker with temporal violation confirmation.

Replaces single-frame, camera-wide violation cooldowns so that:
1. Each worker receives an independent temporary track_id per camera.
2. Violations must persist for ``confirm_hits`` detections before alerting.
3. Cooldowns are tracked per (camera_id, track_id, violation), so multiple
   simultaneous violators in the same camera are never suppressed by each other.
"""

from __future__ import annotations

import time
from dataclasses import dataclass, field


def _iou(a: list[int], b: list[int]) -> float:
    ix1 = max(a[0], b[0])
    iy1 = max(a[1], b[1])
    ix2 = min(a[2], b[2])
    iy2 = min(a[3], b[3])
    iw = max(0, ix2 - ix1)
    ih = max(0, iy2 - iy1)
    inter = iw * ih
    if inter == 0:
        return 0.0
    area_a = max(1, (a[2] - a[0]) * (a[3] - a[1]))
    area_b = max(1, (b[2] - b[0]) * (b[3] - b[1]))
    return inter / float(area_a + area_b - inter)


@dataclass
class _Track:
    track_id: int
    violation: str
    bbox: list[int]
    hits: int = 1
    last_seen: float = field(default_factory=time.monotonic)
    last_alert: float | None = None


class ViolationTracker:
    """Tracks violation boxes per camera and emits confirmed alerts."""

    def __init__(
        self,
        confirm_hits: int = 3,
        iou_threshold: float = 0.30,
        max_age_seconds: float = 5.0,
    ) -> None:
        self.confirm_hits = max(1, confirm_hits)
        self.iou_threshold = iou_threshold
        self.max_age_seconds = max_age_seconds
        self._next_id = 1
        self._tracks: dict[int, _Track] = {}

    def update(
        self,
        detections: list[dict],
        cooldown_seconds: float,
        now: float | None = None,
    ) -> list[dict]:
        """Match violation detections to active tracks and return confirmed alerts."""
        ts = time.monotonic() if now is None else now
        # Prune stale tracks
        stale = [
            tid for tid, tr in self._tracks.items()
            if (ts - tr.last_seen) > self.max_age_seconds
        ]
        for tid in stale:
            self._tracks.pop(tid, None)

        confirmed: list[dict] = []
        matched_ids: set[int] = set()

        for det in detections:
            viol = det.get("violation")
            bbox = det.get("bbox")
            if not viol or not bbox or len(bbox) != 4:
                continue

            best_id = None
            best_score = self.iou_threshold
            for tid, tr in self._tracks.items():
                if tid in matched_ids or tr.violation != viol:
                    continue
                score = _iou(tr.bbox, bbox)
                if score >= best_score:
                    best_score = score
                    best_id = tid

            if best_id is not None:
                tr = self._tracks[best_id]
                tr.bbox = list(bbox)
                tr.hits += 1
                tr.last_seen = ts
                matched_ids.add(best_id)
            else:
                best_id = self._next_id
                self._next_id += 1
                tr = _Track(track_id=best_id, violation=viol, bbox=list(bbox), hits=1, last_seen=ts)
                self._tracks[best_id] = tr
                matched_ids.add(best_id)

            det["track_id"] = best_id

            if tr.hits >= self.confirm_hits and (tr.last_alert is None or (ts - tr.last_alert) >= cooldown_seconds):
                tr.last_alert = ts
                confirmed.append(det)

        return confirmed
