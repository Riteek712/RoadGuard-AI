"""SQLite persistence layer for processed videos, detection summaries, and incidents."""

from __future__ import annotations

import json
import sqlite3
from contextlib import contextmanager
from datetime import datetime, timezone
from pathlib import Path
from typing import Any, Dict, Iterator, List, Optional

from config import DB_PATH


def _utc_now_iso() -> str:
    return datetime.now(timezone.utc).isoformat(timespec="seconds")


class RoadGuardDB:
    """Lightweight SQLite store for RoadGuard AI operational records."""

    def __init__(self, db_path: Path = DB_PATH) -> None:
        self.db_path = Path(db_path)
        self.db_path.parent.mkdir(parents=True, exist_ok=True)
        self._init_schema()

    @contextmanager
    def _connect(self) -> Iterator[sqlite3.Connection]:
        conn = sqlite3.connect(str(self.db_path))
        conn.row_factory = sqlite3.Row
        try:
            yield conn
            conn.commit()
        finally:
            conn.close()

    def _init_schema(self) -> None:
        with self._connect() as conn:
            conn.executescript(
                """
                CREATE TABLE IF NOT EXISTS videos (
                    video_id TEXT PRIMARY KEY,
                    filename TEXT NOT NULL,
                    camera_id TEXT NOT NULL,
                    source_path TEXT NOT NULL,
                    annotated_path TEXT,
                    fps REAL NOT NULL,
                    width INTEGER NOT NULL,
                    height INTEGER NOT NULL,
                    frame_count INTEGER NOT NULL,
                    duration_sec REAL NOT NULL,
                    unique_vehicles INTEGER NOT NULL DEFAULT 0,
                    total_detections INTEGER NOT NULL DEFAULT 0,
                    vehicle_distribution_json TEXT NOT NULL DEFAULT '{}',
                    confidence_stats_json TEXT NOT NULL DEFAULT '{}',
                    processed_at TEXT NOT NULL
                );

                CREATE TABLE IF NOT EXISTS incidents (
                    event_id TEXT PRIMARY KEY,
                    video_id TEXT NOT NULL,
                    camera_id TEXT NOT NULL,
                    event_type TEXT NOT NULL,
                    vehicle_id INTEGER NOT NULL,
                    vehicle_type TEXT NOT NULL,
                    timestamp_sec REAL NOT NULL,
                    duration_sec REAL NOT NULL,
                    confidence REAL NOT NULL,
                    severity TEXT NOT NULL,
                    severity_candidate TEXT NOT NULL,
                    status TEXT NOT NULL DEFAULT 'OPEN',
                    requires_human_review INTEGER NOT NULL DEFAULT 1,
                    evidence_json TEXT NOT NULL,
                    frame_refs_json TEXT NOT NULL,
                    evidence_frame_path TEXT,
                    source_video TEXT NOT NULL,
                    report_json TEXT,
                    analysis_source TEXT NOT NULL DEFAULT 'deterministic_fallback',
                    created_at TEXT NOT NULL,
                    FOREIGN KEY (video_id) REFERENCES videos(video_id)
                );

                CREATE INDEX IF NOT EXISTS idx_incidents_video_id ON incidents(video_id);
                CREATE INDEX IF NOT EXISTS idx_incidents_severity ON incidents(severity);
                CREATE INDEX IF NOT EXISTS idx_incidents_created_at ON incidents(created_at DESC);
                """
            )

    def save_video_result(
        self,
        video_id: str,
        filename: str,
        camera_id: str,
        source_path: str,
        annotated_path: str,
        metadata: Dict[str, Any],
        summary: Dict[str, Any],
    ) -> None:
        with self._connect() as conn:
            conn.execute(
                """
                INSERT OR REPLACE INTO videos (
                    video_id, filename, camera_id, source_path, annotated_path,
                    fps, width, height, frame_count, duration_sec,
                    unique_vehicles, total_detections,
                    vehicle_distribution_json, confidence_stats_json, processed_at
                ) VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?)
                """,
                (
                    video_id,
                    filename,
                    camera_id,
                    source_path,
                    annotated_path,
                    float(metadata.get("fps", 0.0)),
                    int(metadata.get("width", 0)),
                    int(metadata.get("height", 0)),
                    int(metadata.get("frame_count", 0)),
                    float(metadata.get("duration_sec", 0.0)),
                    int(summary.get("unique_vehicles", 0)),
                    int(summary.get("total_detections", 0)),
                    json.dumps(summary.get("vehicle_distribution", {})),
                    json.dumps(summary.get("confidence_stats", {})),
                    _utc_now_iso(),
                ),
            )

    def save_incident(
        self,
        video_id: str,
        event: Dict[str, Any],
        report: Dict[str, Any],
        analysis_source: str,
        evidence_frame_path: Optional[str] = None,
    ) -> None:
        with self._connect() as conn:
            conn.execute(
                """
                INSERT OR REPLACE INTO incidents (
                    event_id, video_id, camera_id, event_type,
                    vehicle_id, vehicle_type, timestamp_sec, duration_sec,
                    confidence, severity, severity_candidate, status,
                    requires_human_review, evidence_json, frame_refs_json,
                    evidence_frame_path, source_video, report_json,
                    analysis_source, created_at
                ) VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?)
                """,
                (
                    event["event_id"],
                    video_id,
                    event["camera_id"],
                    event["event_type"],
                    int(event["vehicle_id"]),
                    event["vehicle_type"],
                    float(event["timestamp"]),
                    float(event["duration"]),
                    float(event["confidence"]),
                    report.get("severity", event["severity_candidate"]),
                    event["severity_candidate"],
                    "OPEN",
                    1 if report.get("requires_human_review", True) else 0,
                    json.dumps(event.get("evidence", [])),
                    json.dumps(event.get("frame_refs", [])),
                    evidence_frame_path,
                    event.get("source_video", ""),
                    json.dumps(report),
                    analysis_source,
                    _utc_now_iso(),
                ),
            )

    def update_incident_status(self, event_id: str, status: str) -> None:
        with self._connect() as conn:
            conn.execute("UPDATE incidents SET status = ? WHERE event_id = ?", (status, event_id))

    def list_videos(self) -> List[Dict[str, Any]]:
        with self._connect() as conn:
            rows = conn.execute("SELECT * FROM videos ORDER BY processed_at DESC").fetchall()
        results = []
        for r in rows:
            d = dict(r)
            d["vehicle_distribution"] = json.loads(d.pop("vehicle_distribution_json"))
            d["confidence_stats"] = json.loads(d.pop("confidence_stats_json"))
            results.append(d)
        return results

    def list_incidents(self, video_id: Optional[str] = None) -> List[Dict[str, Any]]:
        with self._connect() as conn:
            if video_id:
                rows = conn.execute(
                    "SELECT * FROM incidents WHERE video_id = ? ORDER BY timestamp_sec ASC",
                    (video_id,),
                ).fetchall()
            else:
                rows = conn.execute(
                    "SELECT * FROM incidents ORDER BY created_at DESC, timestamp_sec ASC"
                ).fetchall()
        results = []
        for r in rows:
            d = dict(r)
            d["evidence"] = json.loads(d.pop("evidence_json"))
            d["frame_refs"] = json.loads(d.pop("frame_refs_json"))
            d["report"] = json.loads(d.pop("report_json")) if d.get("report_json") else {}
            d["requires_human_review"] = bool(d["requires_human_review"])
            results.append(d)
        return results

    def get_overview_metrics(self) -> Dict[str, int]:
        with self._connect() as conn:
            vid_row = conn.execute(
                "SELECT COUNT(*) AS cnt, COALESCE(SUM(unique_vehicles), 0) AS veh FROM videos"
            ).fetchone()
            inc_row = conn.execute(
                "SELECT COUNT(*) AS active FROM incidents WHERE status = 'OPEN'"
            ).fetchone()
            high_row = conn.execute(
                "SELECT COUNT(*) AS high FROM incidents WHERE severity IN ('HIGH', 'CRITICAL')"
            ).fetchone()
        return {
            "videos_processed": int(vid_row["cnt"]),
            "total_vehicles_detected": int(vid_row["veh"]),
            "active_incidents": int(inc_row["active"]),
            "high_severity_incidents": int(high_row["high"]),
        }
