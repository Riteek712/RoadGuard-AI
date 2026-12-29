"""Unit tests for RoadGuard AI core pipeline components."""

from __future__ import annotations

from pathlib import Path

import cv2
import numpy as np
import pytest

from agent import IncidentInvestigatorAgent
from config import VEHICLE_CLASS_IDS, VEHICLE_CLASS_MAP
from database import RoadGuardDB
from detector import (
    DetectionRecord,
    compute_detection_stats,
    extract_video_metadata,
    validate_video_file,
)
from slm import (
    IncidentReport,
    LocalSLMClient,
    build_fallback_report,
    extract_json_object,
    parse_and_validate_report,
)
from traffic_rules import (
    RuleConfig,
    TrafficEvent,
    TrafficIntelligenceEngine,
    angular_difference_deg,
    determine_baseline_severity,
    point_in_polygon,
)


def _make_record(
    frame_number: int,
    tracking_id: int,
    cx: float,
    cy: float,
    vehicle_type: str = "car",
    class_id: int = 2,
    conf: float = 0.85,
    fps: float = 10.0,
) -> DetectionRecord:
    return DetectionRecord(
        frame_number=frame_number,
        timestamp=round(frame_number / fps, 3),
        tracking_id=tracking_id,
        class_id=class_id,
        vehicle_type=vehicle_type,
        confidence=conf,
        bbox=(cx - 20, cy - 15, cx + 20, cy + 15),
        center=(cx, cy),
    )


def _create_dummy_video(path: Path, width: int = 320, height: int = 240, fps: float = 10.0, frames: int = 20) -> Path:
    fourcc = cv2.VideoWriter_fourcc(*"mp4v")
    writer = cv2.VideoWriter(str(path), fourcc, fps, (width, height))
    assert writer.isOpened()
    for i in range(frames):
        frame = np.zeros((height, width, 3), dtype=np.uint8)
        x = int(20 + i * 10)
        cv2.rectangle(frame, (x, 100), (x + 40, 140), (200, 200, 200), -1)
        writer.write(frame)
    writer.release()
    return path


def test_vehicle_class_mapping():
    assert VEHICLE_CLASS_MAP == {2: "car", 3: "motorcycle", 5: "bus", 7: "truck"}
    assert VEHICLE_CLASS_IDS == [2, 3, 5, 7]


def test_video_validation_and_metadata(tmp_path: Path):
    vid_path = _create_dummy_video(tmp_path / "sample.mp4", width=320, height=240, fps=10.0, frames=25)
    assert validate_video_file(vid_path) == vid_path
    meta = extract_video_metadata(vid_path)
    assert meta.width == 320
    assert meta.height == 240
    assert meta.frame_count == 25
    assert meta.fps == 10.0
    assert meta.duration_sec == 2.5

    bad_ext = tmp_path / "bad.txt"
    bad_ext.write_text("not a video")
    with pytest.raises(ValueError):
        validate_video_file(bad_ext)


def test_unique_tracking_id_counting_and_stats():
    detections = [
        _make_record(0, 1, 100, 100, "car", 2, 0.80),
        _make_record(1, 1, 110, 100, "car", 2, 0.90),
        _make_record(2, 1, 120, 100, "truck", 7, 0.60),  # minority misclass
        _make_record(0, 2, 200, 150, "bus", 5, 0.70),
        _make_record(1, 2, 205, 150, "bus", 5, 0.80),
    ]
    unique, dist, stats = compute_detection_stats(detections)
    assert unique == 2
    assert dist == {"car": 1, "bus": 1}
    assert stats["min"] == 0.6
    assert stats["max"] == 0.9
    assert 0.7 <= stats["mean"] <= 0.8


def test_point_in_polygon_and_angle():
    poly = [(0.0, 0.0), (100.0, 0.0), (100.0, 100.0), (0.0, 100.0)]
    assert point_in_polygon((50.0, 50.0), poly) is True
    assert point_in_polygon((150.0, 50.0), poly) is False
    assert angular_difference_deg(0.0, 180.0) == 180.0
    assert angular_difference_deg(350.0, 10.0) == 20.0


def test_restricted_zone_rule():
    cfg = RuleConfig(
        restricted_zone_norm=[(0.1, 0.1), (0.5, 0.1), (0.5, 0.5), (0.1, 0.5)],
        min_zone_frames=3,
    )
    engine = TrafficIntelligenceEngine(cfg)
    tracks = {
        42: [_make_record(i, 42, 300, 300, "truck", 7, 0.88) for i in range(6)],
    }
    events = engine.analyze_tracks(tracks, frame_width=1000, frame_height=1000, source_video="test.mp4")
    zone_events = [e for e in events if e.event_type == "restricted_zone_entry"]
    assert len(zone_events) == 1
    assert zone_events[0].vehicle_id == 42
    assert zone_events[0].severity_candidate == "HIGH"
    assert TrafficEvent.model_validate(zone_events[0].model_dump()).event_id == zone_events[0].event_id


def test_stationary_vehicle_rule():
    cfg = RuleConfig(
        restricted_zone_norm=[(0.8, 0.8), (0.95, 0.8), (0.95, 0.95), (0.8, 0.95)],
        stationary_move_threshold_px=10.0,
        stationary_min_duration_sec=3.0,
    )
    engine = TrafficIntelligenceEngine(cfg)
    # 40 frames at 10 fps = 3.9s duration, tiny 2px jitter
    tracks = {
        7: [_make_record(i, 7, 200 + (i % 2) * 2, 200, "car", 2, 0.82, fps=10.0) for i in range(40)],
    }
    events = engine.analyze_tracks(tracks, frame_width=640, frame_height=480, source_video="test.mp4")
    stat_events = [e for e in events if e.event_type == "stationary_vehicle"]
    assert len(stat_events) == 1
    assert stat_events[0].duration >= 3.0


def test_wrong_way_rule():
    cfg = RuleConfig(
        restricted_zone_norm=[(0.8, 0.8), (0.95, 0.8), (0.95, 0.95), (0.8, 0.95)],
        expected_direction_deg=0.0,  # Expect left -> right (+x)
        wrong_way_angle_threshold_deg=125.0,
        min_track_observations=10,
    )
    engine = TrafficIntelligenceEngine(cfg)
    # Moving right -> left (-x)
    tracks = {
        99: [_make_record(i, 99, 500 - i * 15, 200, "car", 2, 0.90, fps=10.0) for i in range(12)],
    }
    events = engine.analyze_tracks(tracks, frame_width=640, frame_height=480, source_video="test.mp4")
    ww_events = [e for e in events if e.event_type == "wrong_way_movement"]
    assert len(ww_events) == 1
    assert ww_events[0].severity_candidate in ("HIGH", "CRITICAL")


def test_slm_json_parsing_and_fallback():
    event = {
        "event_id": "RZE-12-ABC123",
        "event_type": "restricted_zone_entry",
        "vehicle_id": 12,
        "vehicle_type": "truck",
        "duration": 4.2,
        "confidence": 0.86,
        "evidence": ["Vehicle tracking ID 12 entered the configured polygon."],
        "frame_refs": [10, 20, 30],
        "severity_candidate": "HIGH",
    }

    # Valid fenced JSON
    raw_ok = """```json
    {"incident_type": "restricted_zone_entry", "severity": "HIGH", "incident_summary": "Truck entered zone.", "evidence": ["Extra context."], "recommended_action": "Verify clip.", "requires_human_review": false}
    ```"""
    assert extract_json_object(raw_ok) is not None
    report, used_slm = parse_and_validate_report(raw_ok, event)
    assert used_slm is True
    assert report.requires_human_review is True  # Safety invariant enforced
    assert "Vehicle tracking ID 12 entered the configured polygon." in report.evidence

    # Malformed JSON falls back cleanly
    bad_report, used_slm_bad = parse_and_validate_report("not valid json at all", event)
    assert used_slm_bad is False
    assert isinstance(bad_report, IncidentReport)
    assert bad_report.requires_human_review is True
    assert build_fallback_report(event).severity == "HIGH"


def test_agent_and_database_roundtrip(tmp_path: Path):
    db = RoadGuardDB(db_path=tmp_path / "test.db")
    db.save_video_result(
        video_id="VID-TEST1",
        filename="sample.mp4",
        camera_id="CAM-01",
        source_path="/tmp/sample.mp4",
        annotated_path="/tmp/sample_ann.mp4",
        metadata={"fps": 10.0, "width": 640, "height": 480, "frame_count": 30, "duration_sec": 3.0},
        summary={"unique_vehicles": 2, "total_detections": 20, "vehicle_distribution": {"car": 2}, "confidence_stats": {"mean": 0.82}},
    )
    event = {
        "event_id": "RZE-1-XYZ",
        "camera_id": "CAM-01",
        "event_type": "restricted_zone_entry",
        "vehicle_id": 1,
        "vehicle_type": "car",
        "timestamp": 1.0,
        "duration": 2.0,
        "confidence": 0.8,
        "evidence": ["Entered zone."],
        "frame_refs": [10, 15, 20],
        "source_video": "sample.mp4",
        "severity_candidate": "HIGH",
    }
    agent = IncidentInvestigatorAgent(slm_client=LocalSLMClient(enabled=False))
    report, source = agent.investigate(event)
    assert source == "deterministic_fallback"
    db.save_incident("VID-TEST1", event, report.model_dump(), source)

    metrics = db.get_overview_metrics()
    assert metrics["videos_processed"] == 1
    assert metrics["total_vehicles_detected"] == 2
    assert metrics["active_incidents"] == 1
    assert metrics["high_severity_incidents"] == 1
    assert determine_baseline_severity("wrong_way_movement", "truck", 3.0, 0.9) == "CRITICAL"
