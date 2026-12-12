"""SQLite persistence and analytics helpers for HINCOL AI PPE Monitor."""

from __future__ import annotations

import json
import os
import sqlite3
from contextlib import contextmanager
from datetime import datetime, timedelta, timezone
from pathlib import Path
from typing import Any, Iterator

VALID_STATUSES = ("OPEN", "ACKNOWLEDGED", "RESOLVED")


def get_db_path() -> str:
    return os.getenv("DATABASE_PATH", "data/hincol.db")


def connect() -> sqlite3.Connection:
    db_path = get_db_path()
    Path(db_path).parent.mkdir(parents=True, exist_ok=True)
    con = sqlite3.connect(db_path, check_same_thread=False, timeout=10.0)
    con.row_factory = sqlite3.Row
    con.execute("PRAGMA busy_timeout = 5000")
    con.execute("PRAGMA journal_mode = WAL")
    return con


@contextmanager
def db_session() -> Iterator[sqlite3.Connection]:
    con = connect()
    try:
        yield con
        con.commit()
    except Exception:
        con.rollback()
        raise
    finally:
        con.close()


def init_db() -> None:
    """Create tables if missing and apply safe additive schema migrations."""
    with db_session() as con:
        con.execute(
            """CREATE TABLE IF NOT EXISTS events (
                id INTEGER PRIMARY KEY AUTOINCREMENT,
                camera_id TEXT NOT NULL,
                camera_name TEXT NOT NULL,
                violation TEXT NOT NULL,
                confidence REAL NOT NULL,
                created_at TEXT NOT NULL,
                evidence_path TEXT,
                status TEXT NOT NULL DEFAULT 'OPEN',
                acknowledged_by TEXT,
                acknowledged_at TEXT,
                notes TEXT,
                detection_mode TEXT NOT NULL DEFAULT 'YOLO_MODEL',
                bbox_json TEXT
            )"""
        )
        existing_cols = {
            row["name"] for row in con.execute("PRAGMA table_info(events)").fetchall()
        }
        migrations = {
            "status": "ALTER TABLE events ADD COLUMN status TEXT NOT NULL DEFAULT 'OPEN'",
            "acknowledged_by": "ALTER TABLE events ADD COLUMN acknowledged_by TEXT",
            "acknowledged_at": "ALTER TABLE events ADD COLUMN acknowledged_at TEXT",
            "notes": "ALTER TABLE events ADD COLUMN notes TEXT",
            "detection_mode": "ALTER TABLE events ADD COLUMN detection_mode TEXT NOT NULL DEFAULT 'YOLO_MODEL'",
            "bbox_json": "ALTER TABLE events ADD COLUMN bbox_json TEXT",
        }
        for col, ddl in migrations.items():
            if col not in existing_cols:
                con.execute(ddl)
        con.execute("CREATE INDEX IF NOT EXISTS idx_events_created_at ON events(created_at DESC)")
        con.execute("CREATE INDEX IF NOT EXISTS idx_events_camera_id ON events(camera_id)")
        con.execute("CREATE INDEX IF NOT EXISTS idx_events_status ON events(status)")


def _serialize_row(row: sqlite3.Row) -> dict[str, Any]:
    data = dict(row)
    ep = data.get("evidence_path")
    data["evidence_url"] = f"/api/evidence/{Path(ep).name}" if ep else None
    raw_bbox = data.get("bbox_json")
    try:
        data["bbox"] = json.loads(raw_bbox) if raw_bbox else None
    except Exception:
        data["bbox"] = None
    return data


def add_event(
    camera_id: str,
    camera_name: str,
    violation: str,
    confidence: float,
    evidence_path: str | None = None,
    detection_mode: str = "YOLO_MODEL",
    bbox: list[int] | None = None,
) -> int:
    created_at = datetime.now(timezone.utc).isoformat()
    bbox_json = json.dumps(bbox) if bbox is not None else None
    with db_session() as con:
        cur = con.execute(
            """INSERT INTO events(
                camera_id, camera_name, violation, confidence, created_at,
                evidence_path, status, detection_mode, bbox_json
            ) VALUES(?,?,?,?,?,?,?,?,?)""",
            (
                camera_id,
                camera_name,
                violation,
                float(confidence),
                created_at,
                evidence_path,
                "OPEN",
                detection_mode,
                bbox_json,
            ),
        )
        return int(cur.lastrowid)


def get_event(event_id: int) -> dict[str, Any] | None:
    with db_session() as con:
        row = con.execute("SELECT * FROM events WHERE id = ?", (event_id,)).fetchone()
        return _serialize_row(row) if row else None


def get_events(
    limit: int = 100,
    offset: int = 0,
    camera_id: str | None = None,
    violation: str | None = None,
    status: str | None = None,
    search: str | None = None,
) -> list[dict[str, Any]]:
    clauses: list[str] = []
    params: list[Any] = []
    if camera_id:
        clauses.append("camera_id = ?")
        params.append(camera_id)
    if violation:
        clauses.append("violation = ?")
        params.append(violation)
    if status:
        clauses.append("UPPER(status) = ?")
        params.append(status.upper())
    if search:
        like = f"%{search.strip()}%"
        clauses.append("(camera_name LIKE ? OR camera_id LIKE ? OR violation LIKE ? OR COALESCE(notes, '') LIKE ?)")
        params.extend([like, like, like, like])

    where = f"WHERE {' AND '.join(clauses)}" if clauses else ""
    sql = f"SELECT * FROM events {where} ORDER BY id DESC LIMIT ? OFFSET ?"
    params.extend([limit, offset])

    with db_session() as con:
        rows = con.execute(sql, params).fetchall()
        return [_serialize_row(r) for r in rows]


def update_event_status(
    event_id: int,
    status: str,
    acknowledged_by: str | None = None,
    notes: str | None = None,
) -> dict[str, Any] | None:
    norm_status = status.strip().upper()
    if norm_status not in VALID_STATUSES:
        raise ValueError(f"Invalid status '{status}'. Must be one of {VALID_STATUSES}")

    ack_at = datetime.now(timezone.utc).isoformat() if norm_status != "OPEN" else None
    with db_session() as con:
        existing = con.execute("SELECT id FROM events WHERE id = ?", (event_id,)).fetchone()
        if not existing:
            return None
        con.execute(
            """UPDATE events
               SET status = ?,
                   acknowledged_by = COALESCE(?, acknowledged_by),
                   acknowledged_at = ?,
                   notes = COALESCE(?, notes)
               WHERE id = ?""",
            (norm_status, acknowledged_by, ack_at, notes, event_id),
        )
        row = con.execute("SELECT * FROM events WHERE id = ?", (event_id,)).fetchone()
        return _serialize_row(row) if row else None


def delete_event(event_id: int) -> bool:
    with db_session() as con:
        cur = con.execute("DELETE FROM events WHERE id = ?", (event_id,))
        return cur.rowcount > 0


def clear_events(detection_mode: str | None = None) -> int:
    with db_session() as con:
        if detection_mode:
            cur = con.execute("DELETE FROM events WHERE detection_mode = ?", (detection_mode,))
        else:
            cur = con.execute("DELETE FROM events")
        return int(cur.rowcount)


def get_stats() -> dict[str, Any]:
    with db_session() as con:
        total = con.execute("SELECT COUNT(*) FROM events").fetchone()[0]
        by_status_rows = con.execute(
            "SELECT COALESCE(status, 'OPEN') AS status, COUNT(*) AS n FROM events GROUP BY status"
        ).fetchall()
        by_status = {r["status"]: r["n"] for r in by_status_rows}

        by_type_rows = con.execute(
            "SELECT violation, COUNT(*) AS n FROM events GROUP BY violation ORDER BY n DESC"
        ).fetchall()
        by_camera_rows = con.execute(
            "SELECT camera_id, camera_name, COUNT(*) AS n FROM events GROUP BY camera_id, camera_name ORDER BY n DESC"
        ).fetchall()
        by_mode_rows = con.execute(
            "SELECT COALESCE(detection_mode, 'YOLO_MODEL') AS mode, COUNT(*) AS n FROM events GROUP BY detection_mode"
        ).fetchall()

        cutoff = (datetime.now(timezone.utc) - timedelta(hours=24)).isoformat()
        recent_rows = con.execute(
            "SELECT created_at FROM events WHERE created_at >= ? ORDER BY created_at ASC",
            (cutoff,),
        ).fetchall()

    now = datetime.now(timezone.utc).replace(minute=0, second=0, microsecond=0)
    buckets: dict[str, int] = {}
    for offset in range(11, -1, -1):
        slot = now - timedelta(hours=offset)
        buckets[slot.strftime("%H:00")] = 0
    for row in recent_rows:
        try:
            dt = datetime.fromisoformat(row["created_at"]).astimezone(timezone.utc)
            label = dt.replace(minute=0, second=0, microsecond=0).strftime("%H:00")
            if label in buckets:
                buckets[label] += 1
        except Exception:
            continue

    return {
        "total_violations": total,
        "open_violations": by_status.get("OPEN", 0),
        "acknowledged_violations": by_status.get("ACKNOWLEDGED", 0),
        "resolved_violations": by_status.get("RESOLVED", 0),
        "by_type": {r["violation"]: r["n"] for r in by_type_rows},
        "by_camera": [
            {"camera_id": r["camera_id"], "camera_name": r["camera_name"], "count": r["n"]}
            for r in by_camera_rows
        ],
        "by_mode": {r["mode"]: r["n"] for r in by_mode_rows},
        "hourly_trend": [{"hour": k, "count": v} for k, v in buckets.items()],
    }
