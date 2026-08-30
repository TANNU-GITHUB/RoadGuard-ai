"""SQLite persistence for cameras, observations, events, evidence, and metrics."""
from __future__ import annotations

import json
import sqlite3
import threading
from datetime import datetime, timezone
from pathlib import Path
from typing import Any, Optional

from . import config

_lock = threading.Lock()
_conn: sqlite3.Connection | None = None


def _utc() -> str:
    return datetime.now(timezone.utc).isoformat()


def get_conn() -> sqlite3.Connection:
    global _conn
    if _conn is None:
        path = Path(config.DATABASE_PATH)
        path.parent.mkdir(parents=True, exist_ok=True)
        _conn = sqlite3.connect(str(path), check_same_thread=False)
        _conn.row_factory = sqlite3.Row
        init_schema(_conn)
        seed_default_camera(_conn)
    return _conn


def reset_connection() -> None:
    global _conn
    with _lock:
        if _conn is not None:
            _conn.close()
        _conn = None


def init_schema(conn: sqlite3.Connection) -> None:
    conn.executescript(
        """
        CREATE TABLE IF NOT EXISTS cameras (
            id TEXT PRIMARY KEY,
            name TEXT NOT NULL,
            source TEXT,
            location TEXT,
            expected_direction TEXT,
            expected_direction_deg REAL,
            enabled INTEGER NOT NULL DEFAULT 1
        );

        CREATE TABLE IF NOT EXISTS vehicle_observations (
            id INTEGER PRIMARY KEY AUTOINCREMENT,
            camera_id TEXT NOT NULL,
            track_id INTEGER NOT NULL,
            vehicle_class TEXT,
            plate TEXT,
            plate_raw TEXT,
            plate_confidence REAL,
            plate_valid INTEGER,
            validation_status TEXT,
            first_seen TEXT,
            last_seen TEXT
        );

        CREATE TABLE IF NOT EXISTS events (
            id INTEGER PRIMARY KEY AUTOINCREMENT,
            event_type TEXT NOT NULL,
            camera_id TEXT NOT NULL,
            track_id INTEGER,
            timestamp TEXT NOT NULL,
            vehicle_class TEXT,
            plate TEXT,
            plate_raw TEXT,
            confidence REAL,
            pipeline_status TEXT NOT NULL,
            review_status TEXT NOT NULL DEFAULT 'UNREVIEWED',
            review_reason TEXT,
            review_timestamp TEXT,
            suppression_reason TEXT,
            evidence_path TEXT,
            metadata TEXT,
            component_scores TEXT,
            created_at TEXT NOT NULL
        );

        CREATE TABLE IF NOT EXISTS evidence (
            id INTEGER PRIMARY KEY AUTOINCREMENT,
            event_id INTEGER NOT NULL,
            file_path TEXT NOT NULL,
            timestamp TEXT NOT NULL,
            FOREIGN KEY(event_id) REFERENCES events(id)
        );

        CREATE TABLE IF NOT EXISTS metrics_snapshots (
            id INTEGER PRIMARY KEY AUTOINCREMENT,
            timestamp TEXT NOT NULL,
            fps REAL,
            latency_ms REAL,
            event_counts TEXT,
            ocr_stats TEXT,
            camera_health TEXT
        );
        """
    )
    conn.commit()


def seed_default_camera(conn: sqlite3.Connection) -> None:
    conn.execute(
        """
        INSERT OR IGNORE INTO cameras
        (id, name, source, location, expected_direction, expected_direction_deg, enabled)
        VALUES (?, ?, ?, ?, ?, ?, 1)
        """,
        (
            config.CAMERA_ID,
            config.CAMERA_NAME,
            str(config.VIDEO_SOURCE),
            config.CAMERA_LOCATION,
            config.EXPECTED_DIRECTION,
            config.EXPECTED_DIRECTION_DEG,
        ),
    )
    conn.commit()


def upsert_camera(data: dict[str, Any]) -> dict[str, Any]:
    conn = get_conn()
    with _lock:
        conn.execute(
            """
            INSERT INTO cameras (id, name, source, location, expected_direction, expected_direction_deg, enabled)
            VALUES (?, ?, ?, ?, ?, ?, ?)
            ON CONFLICT(id) DO UPDATE SET
              name=excluded.name,
              source=excluded.source,
              location=excluded.location,
              expected_direction=excluded.expected_direction,
              expected_direction_deg=excluded.expected_direction_deg,
              enabled=excluded.enabled
            """,
            (
                data["id"],
                data.get("name") or data["id"],
                data.get("source"),
                data.get("location"),
                data.get("expected_direction"),
                data.get("expected_direction_deg"),
                1 if data.get("enabled", True) else 0,
            ),
        )
        conn.commit()
    return get_camera(data["id"])


def list_cameras() -> list[dict[str, Any]]:
    conn = get_conn()
    rows = conn.execute("SELECT * FROM cameras ORDER BY id").fetchall()
    return [dict(r) for r in rows]


def get_camera(camera_id: str) -> dict[str, Any] | None:
    conn = get_conn()
    row = conn.execute("SELECT * FROM cameras WHERE id = ?", (camera_id,)).fetchone()
    return dict(row) if row else None


def insert_event(payload: dict[str, Any]) -> int:
    conn = get_conn()
    with _lock:
        cur = conn.execute(
            """
            INSERT INTO events (
                event_type, camera_id, track_id, timestamp, vehicle_class, plate, plate_raw,
                confidence, pipeline_status, review_status, suppression_reason, evidence_path,
                metadata, component_scores, created_at
            ) VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?)
            """,
            (
                payload["event_type"],
                payload["camera_id"],
                payload.get("track_id"),
                payload.get("timestamp") or _utc(),
                payload.get("vehicle_class"),
                payload.get("plate"),
                payload.get("plate_raw"),
                payload.get("confidence"),
                payload.get("pipeline_status", "DETECTED"),
                payload.get("review_status", "UNREVIEWED"),
                payload.get("suppression_reason"),
                payload.get("evidence_path"),
                json.dumps(payload.get("metadata") or {}),
                json.dumps(payload.get("component_scores") or {}),
                _utc(),
            ),
        )
        conn.commit()
        return int(cur.lastrowid)


def attach_evidence(event_id: int, file_path: str) -> None:
    conn = get_conn()
    with _lock:
        conn.execute(
            "INSERT INTO evidence (event_id, file_path, timestamp) VALUES (?, ?, ?)",
            (event_id, file_path, _utc()),
        )
        conn.execute(
            "UPDATE events SET evidence_path = ? WHERE id = ?",
            (file_path, event_id),
        )
        conn.commit()


def get_event(event_id: int) -> dict[str, Any] | None:
    conn = get_conn()
    row = conn.execute("SELECT * FROM events WHERE id = ?", (event_id,)).fetchone()
    if not row:
        return None
    return _event_row(row)


def list_events(
    *,
    event_type: str | None = None,
    camera_id: str | None = None,
    review_status: str | None = None,
    pipeline_status: str | None = None,
    min_confidence: float | None = None,
    since: str | None = None,
    until: str | None = None,
    limit: int = 100,
    offset: int = 0,
) -> list[dict[str, Any]]:
    conn = get_conn()
    clauses = []
    args: list[Any] = []
    if event_type:
        clauses.append("event_type = ?")
        args.append(event_type)
    if camera_id:
        clauses.append("camera_id = ?")
        args.append(camera_id)
    if review_status:
        clauses.append("review_status = ?")
        args.append(review_status)
    if pipeline_status:
        clauses.append("pipeline_status = ?")
        args.append(pipeline_status)
    if min_confidence is not None:
        clauses.append("confidence >= ?")
        args.append(min_confidence)
    if since:
        clauses.append("timestamp >= ?")
        args.append(since)
    if until:
        clauses.append("timestamp <= ?")
        args.append(until)
    where = (" WHERE " + " AND ".join(clauses)) if clauses else ""
    args.extend([limit, offset])
    rows = conn.execute(
        f"SELECT * FROM events{where} ORDER BY id DESC LIMIT ? OFFSET ?",
        args,
    ).fetchall()
    return [_event_row(r) for r in rows]


def review_event(event_id: int, review_status: str, reason: str | None) -> dict[str, Any] | None:
    allowed = {"CONFIRMED", "REJECTED", "REVIEW_REQUIRED"}
    if review_status not in allowed:
        raise ValueError(f"review_status must be one of {sorted(allowed)}")
    conn = get_conn()
    with _lock:
        conn.execute(
            """
            UPDATE events
            SET review_status = ?, review_reason = ?, review_timestamp = ?
            WHERE id = ?
            """,
            (review_status, reason, _utc(), event_id),
        )
        conn.commit()
    return get_event(event_id)


def correlate_plate(camera_id: str, track_id: int, plate: str, plate_raw: str | None, conf: float | None) -> int:
    """Attach a late plate reading to prior events for this track."""
    conn = get_conn()
    with _lock:
        cur = conn.execute(
            """
            UPDATE events
            SET plate = ?, plate_raw = ?
            WHERE camera_id = ? AND track_id = ? AND (plate IS NULL OR plate = '')
            """,
            (plate, plate_raw, camera_id, track_id),
        )
        conn.commit()
        return cur.rowcount


def upsert_observation(obs: dict[str, Any]) -> None:
    conn = get_conn()
    with _lock:
        existing = conn.execute(
            """
            SELECT id FROM vehicle_observations
            WHERE camera_id = ? AND track_id = ?
            ORDER BY id DESC LIMIT 1
            """,
            (obs["camera_id"], obs["track_id"]),
        ).fetchone()
        if existing:
            conn.execute(
                """
                UPDATE vehicle_observations SET
                  vehicle_class = ?, plate = ?, plate_raw = ?, plate_confidence = ?,
                  plate_valid = ?, validation_status = ?, last_seen = ?
                WHERE id = ?
                """,
                (
                    obs.get("vehicle_class"),
                    obs.get("plate"),
                    obs.get("plate_raw"),
                    obs.get("plate_confidence"),
                    1 if obs.get("plate_valid") else 0 if obs.get("plate_valid") is not None else None,
                    obs.get("validation_status"),
                    obs.get("last_seen") or _utc(),
                    existing["id"],
                ),
            )
        else:
            conn.execute(
                """
                INSERT INTO vehicle_observations (
                    camera_id, track_id, vehicle_class, plate, plate_raw, plate_confidence,
                    plate_valid, validation_status, first_seen, last_seen
                ) VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?)
                """,
                (
                    obs["camera_id"],
                    obs["track_id"],
                    obs.get("vehicle_class"),
                    obs.get("plate"),
                    obs.get("plate_raw"),
                    obs.get("plate_confidence"),
                    1 if obs.get("plate_valid") else 0 if obs.get("plate_valid") is not None else None,
                    obs.get("validation_status"),
                    obs.get("first_seen") or _utc(),
                    obs.get("last_seen") or _utc(),
                ),
            )
        conn.commit()


def list_observations(limit: int = 100) -> list[dict[str, Any]]:
    conn = get_conn()
    rows = conn.execute(
        "SELECT * FROM vehicle_observations ORDER BY id DESC LIMIT ?",
        (limit,),
    ).fetchall()
    return [dict(r) for r in rows]


def analytics_summary() -> dict[str, Any]:
    conn = get_conn()
    total = conn.execute("SELECT COUNT(*) AS c FROM events").fetchone()["c"]
    by_type = {
        r["event_type"]: r["c"]
        for r in conn.execute(
            "SELECT event_type, COUNT(*) AS c FROM events GROUP BY event_type"
        ).fetchall()
    }
    by_review = {
        r["review_status"]: r["c"]
        for r in conn.execute(
            "SELECT review_status, COUNT(*) AS c FROM events GROUP BY review_status"
        ).fetchall()
    }
    by_pipeline = {
        r["pipeline_status"]: r["c"]
        for r in conn.execute(
            "SELECT pipeline_status, COUNT(*) AS c FROM events GROUP BY pipeline_status"
        ).fetchall()
    }
    vehicles = conn.execute("SELECT COUNT(*) AS c FROM vehicle_observations").fetchone()["c"]
    plates = conn.execute(
        "SELECT COUNT(*) AS c FROM vehicle_observations WHERE plate IS NOT NULL AND plate != ''"
    ).fetchone()["c"]
    avg_conf_row = conn.execute(
        "SELECT AVG(confidence) AS a FROM events WHERE pipeline_status = 'CONFIRMED'"
    ).fetchone()
    return {
        "total_events": total,
        "events_by_type": by_type,
        "events_by_review_status": by_review,
        "events_by_pipeline_status": by_pipeline,
        "vehicle_observations": vehicles,
        "anpr_observations": plates,
        "avg_confirmed_confidence": round(avg_conf_row["a"], 4) if avg_conf_row["a"] is not None else None,
    }


def analytics_timeline(limit: int = 200) -> list[dict[str, Any]]:
    conn = get_conn()
    rows = conn.execute(
        """
        SELECT timestamp, event_type, pipeline_status, confidence, camera_id, track_id
        FROM events ORDER BY id DESC LIMIT ?
        """,
        (limit,),
    ).fetchall()
    return [dict(r) for r in rows]


def insert_metrics_snapshot(payload: dict[str, Any]) -> None:
    conn = get_conn()
    with _lock:
        conn.execute(
            """
            INSERT INTO metrics_snapshots (timestamp, fps, latency_ms, event_counts, ocr_stats, camera_health)
            VALUES (?, ?, ?, ?, ?, ?)
            """,
            (
                _utc(),
                payload.get("fps"),
                payload.get("latency_ms"),
                json.dumps(payload.get("event_counts") or {}),
                json.dumps(payload.get("ocr_stats") or {}),
                json.dumps(payload.get("camera_health") or {}),
            ),
        )
        conn.commit()


def clear_events() -> None:
    conn = get_conn()
    with _lock:
        conn.execute("DELETE FROM evidence")
        conn.execute("DELETE FROM events")
        conn.commit()


def _event_row(row: sqlite3.Row) -> dict[str, Any]:
    d = dict(row)
    for key in ("metadata", "component_scores"):
        raw = d.get(key)
        if isinstance(raw, str) and raw:
            try:
                d[key] = json.loads(raw)
            except json.JSONDecodeError:
                pass
    return d
