"""Deterministic computer-vision traffic intelligence rules engine.

Note: These rules detect *potential* road safety events from uncalibrated camera
coordinates. They do not estimate physical speeds and do not claim legal violations.
"""

from __future__ import annotations

import math
import uuid
from typing import Dict, List, Literal, Optional, Sequence, Tuple

import cv2
import numpy as np
from pydantic import BaseModel, Field

from config import (
    BASE_SEVERITY_BY_EVENT,
    DEFAULT_CAMERA_ID,
    DEFAULT_EXPECTED_DIRECTION_DEG,
    DEFAULT_MIN_TRACK_OBSERVATIONS,
    DEFAULT_RESTRICTED_ZONE_NORM,
    DEFAULT_STATIONARY_MIN_DURATION_SEC,
    DEFAULT_STATIONARY_MOVE_THRESHOLD_PX,
    DEFAULT_WRONG_WAY_ANGLE_THRESHOLD_DEG,
    HEAVY_VEHICLE_TYPES,
)
from detector import DetectionRecord

EventType = Literal["restricted_zone_entry", "stationary_vehicle", "wrong_way_movement"]
SeverityLevel = Literal["LOW", "MEDIUM", "HIGH", "CRITICAL"]


class TrafficEvent(BaseModel):
    """Structured potential road-safety event produced by deterministic CV rules."""

    event_id: str
    camera_id: str
    event_type: EventType
    vehicle_id: int
    vehicle_type: str
    timestamp: float
    duration: float = Field(ge=0.0)
    confidence: float = Field(ge=0.0, le=1.0)
    evidence: List[str]
    frame_refs: List[int] = Field(default_factory=list)
    evidence_bbox: Optional[Tuple[float, float, float, float]] = None
    source_video: str
    severity_candidate: SeverityLevel
    uncertain: bool = True


class RuleConfig(BaseModel):
    """Configurable thresholds for the traffic intelligence engine."""

    camera_id: str = DEFAULT_CAMERA_ID
    restricted_zone_norm: List[Tuple[float, float]] = Field(
        default_factory=lambda: list(DEFAULT_RESTRICTED_ZONE_NORM)
    )
    min_zone_frames: int = 3
    stationary_move_threshold_px: float = DEFAULT_STATIONARY_MOVE_THRESHOLD_PX
    stationary_min_duration_sec: float = DEFAULT_STATIONARY_MIN_DURATION_SEC
    expected_direction_deg: float = DEFAULT_EXPECTED_DIRECTION_DEG
    wrong_way_angle_threshold_deg: float = DEFAULT_WRONG_WAY_ANGLE_THRESHOLD_DEG
    min_track_observations: int = DEFAULT_MIN_TRACK_OBSERVATIONS
    min_displacement_px_for_direction: float = 35.0


def _majority_vehicle_type(records: Sequence[DetectionRecord]) -> str:
    counts: Dict[str, int] = {}
    for rec in records:
        counts[rec.vehicle_type] = counts.get(rec.vehicle_type, 0) + 1
    return max(counts.items(), key=lambda kv: kv[1])[0]


def _mean_confidence(records: Sequence[DetectionRecord]) -> float:
    return round(float(np.mean([r.confidence for r in records])), 4) if records else 0.0


def determine_baseline_severity(
    event_type: str,
    vehicle_type: str,
    duration_sec: float,
    confidence: float,
) -> SeverityLevel:
    """Deterministic baseline severity rule used as an anchor for SLM analysis."""
    base = BASE_SEVERITY_BY_EVENT.get(event_type, "MEDIUM")
    if event_type == "restricted_zone_entry":
        if vehicle_type in HEAVY_VEHICLE_TYPES or duration_sec >= 4.0:
            return "HIGH"
        if confidence < 0.45:
            return "MEDIUM"
        return "HIGH"
    if event_type == "wrong_way_movement":
        if vehicle_type in HEAVY_VEHICLE_TYPES or duration_sec >= 2.0:
            return "CRITICAL"
        return "HIGH"
    if event_type == "stationary_vehicle":
        if duration_sec >= 8.0 or vehicle_type in HEAVY_VEHICLE_TYPES:
            return "HIGH"
        if duration_sec >= 3.0:
            return "MEDIUM"
        return "LOW"
    return base  # type: ignore[return-value]


def point_in_polygon(point: Tuple[float, float], polygon_px: Sequence[Tuple[float, float]]) -> bool:
    """Return True if point (x, y) is inside or on the boundary of polygon_px."""
    if len(polygon_px) < 3:
        return False
    contour = np.array(polygon_px, dtype=np.float32).reshape((-1, 1, 2))
    res = cv2.pointPolygonTest(contour, (float(point[0]), float(point[1])), False)
    return res >= 0


def angular_difference_deg(angle_a: float, angle_b: float) -> float:
    """Smallest angular difference between two headings in degrees [0, 180]."""
    diff = abs(angle_a - angle_b) % 360.0
    return 360.0 - diff if diff > 180.0 else diff


def _make_event_id(event_type: str, vehicle_id: int) -> str:
    prefix = {
        "restricted_zone_entry": "RZE",
        "stationary_vehicle": "STV",
        "wrong_way_movement": "WWM",
    }.get(event_type, "EVT")
    return f"{prefix}-{vehicle_id}-{uuid.uuid4().hex[:6].upper()}"


class TrafficIntelligenceEngine:
    """Evaluates tracked vehicle trajectories against deterministic road-safety rules."""

    def __init__(self, config: Optional[RuleConfig] = None) -> None:
        self.config = config or RuleConfig()

    def analyze_tracks(
        self,
        tracks: Dict[int, List[DetectionRecord]],
        frame_width: int,
        frame_height: int,
        source_video: str,
        enable_wrong_way: bool = True,
    ) -> List[TrafficEvent]:
        """Run all enabled deterministic rules across tracked vehicle histories."""
        polygon_px: List[Tuple[float, float]] = [
            (x * frame_width, y * frame_height) for x, y in self.config.restricted_zone_norm
        ]

        events: List[TrafficEvent] = []
        for tracking_id, raw_records in sorted(tracks.items()):
            if tracking_id < 0 or not raw_records:
                continue
            records = sorted(raw_records, key=lambda r: r.frame_number)

            zone_evt = self._check_restricted_zone(tracking_id, records, polygon_px, source_video)
            if zone_evt:
                events.append(zone_evt)

            stat_evt = self._check_stationary_vehicle(tracking_id, records, source_video)
            if stat_evt:
                events.append(stat_evt)

            if enable_wrong_way:
                ww_evt = self._check_wrong_way(tracking_id, records, source_video)
                if ww_evt:
                    events.append(ww_evt)

        events.sort(key=lambda e: e.timestamp)
        return events

    def _check_restricted_zone(
        self,
        tracking_id: int,
        records: List[DetectionRecord],
        polygon_px: List[Tuple[float, float]],
        source_video: str,
    ) -> Optional[TrafficEvent]:
        if len(polygon_px) < 3:
            return None
        inside = [r for r in records if point_in_polygon(r.center, polygon_px)]
        if len(inside) < self.config.min_zone_frames:
            return None

        first, last = inside[0], inside[-1]
        duration = round(max(0.0, last.timestamp - first.timestamp), 2)
        vehicle_type = _majority_vehicle_type(inside)
        conf = _mean_confidence(inside)
        severity = determine_baseline_severity("restricted_zone_entry", vehicle_type, duration, conf)

        evidence = [
            f"Vehicle tracking ID {tracking_id} ({vehicle_type}) entered the configured restricted-zone polygon.",
            f"Observed inside the zone across {len(inside)} frames (frames {first.frame_number}–{last.frame_number}).",
            f"Estimated dwell time inside zone: {duration:.2f}s (mean detector confidence {conf:.2f}).",
            "Note: Uncalibrated CCTV zone check — operator confirmation required.",
        ]
        return TrafficEvent(
            event_id=_make_event_id("restricted_zone_entry", tracking_id),
            camera_id=self.config.camera_id,
            event_type="restricted_zone_entry",
            vehicle_id=tracking_id,
            vehicle_type=vehicle_type,
            timestamp=first.timestamp,
            duration=duration,
            confidence=conf,
            evidence=evidence,
            frame_refs=[first.frame_number, inside[len(inside) // 2].frame_number, last.frame_number],
            evidence_bbox=first.bbox,
            source_video=source_video,
            severity_candidate=severity,
            uncertain=True,
        )

    def _check_stationary_vehicle(
        self,
        tracking_id: int,
        records: List[DetectionRecord],
        source_video: str,
    ) -> Optional[TrafficEvent]:
        if len(records) < 4:
            return None
        duration = records[-1].timestamp - records[0].timestamp
        if duration < self.config.stationary_min_duration_sec:
            return None

        xs = np.array([r.center[0] for r in records], dtype=np.float64)
        ys = np.array([r.center[1] for r in records], dtype=np.float64)
        max_disp = float(np.max(np.hypot(xs - xs[0], ys - ys[0])))

        if max_disp > self.config.stationary_move_threshold_px:
            return None

        vehicle_type = _majority_vehicle_type(records)
        conf = _mean_confidence(records)
        dur_rounded = round(duration, 2)
        severity = determine_baseline_severity("stationary_vehicle", vehicle_type, dur_rounded, conf)

        evidence = [
            f"Vehicle tracking ID {tracking_id} ({vehicle_type}) moved at most {max_disp:.1f} px over {dur_rounded:.2f}s.",
            f"Movement remained below configured threshold ({self.config.stationary_move_threshold_px:.1f} px) for >= {self.config.stationary_min_duration_sec:.1f}s.",
            f"Tracked across {len(records)} observations (frames {records[0].frame_number}–{records[-1].frame_number}).",
            "Note: Could reflect normal congestion or signal stop; requires human review.",
        ]
        return TrafficEvent(
            event_id=_make_event_id("stationary_vehicle", tracking_id),
            camera_id=self.config.camera_id,
            event_type="stationary_vehicle",
            vehicle_id=tracking_id,
            vehicle_type=vehicle_type,
            timestamp=records[0].timestamp,
            duration=dur_rounded,
            confidence=conf,
            evidence=evidence,
            frame_refs=[records[0].frame_number, records[len(records) // 2].frame_number, records[-1].frame_number],
            evidence_bbox=records[len(records) // 2].bbox,
            source_video=source_video,
            severity_candidate=severity,
            uncertain=True,
        )

    def _check_wrong_way(
        self,
        tracking_id: int,
        records: List[DetectionRecord],
        source_video: str,
    ) -> Optional[TrafficEvent]:
        if len(records) < self.config.min_track_observations:
            return None

        dx = records[-1].center[0] - records[0].center[0]
        dy = records[-1].center[1] - records[0].center[1]
        displacement = math.hypot(dx, dy)
        if displacement < self.config.min_displacement_px_for_direction:
            return None

        observed_deg = math.degrees(math.atan2(dy, dx)) % 360.0
        angle_diff = angular_difference_deg(observed_deg, self.config.expected_direction_deg)
        if angle_diff < self.config.wrong_way_angle_threshold_deg:
            return None

        duration = round(max(0.0, records[-1].timestamp - records[0].timestamp), 2)
        vehicle_type = _majority_vehicle_type(records)
        conf = _mean_confidence(records)
        severity = determine_baseline_severity("wrong_way_movement", vehicle_type, duration, conf)

        evidence = [
            f"Vehicle tracking ID {tracking_id} ({vehicle_type}) traveled heading {observed_deg:.1f}° vs expected {self.config.expected_direction_deg:.1f}° (delta {angle_diff:.1f}°).",
            f"Net image-plane displacement: {displacement:.1f} px across {len(records)} frames ({duration:.2f}s).",
            f"Exceeds wrong-way angular threshold of {self.config.wrong_way_angle_threshold_deg:.1f}°.",
            "Note: Camera perspective is uncalibrated; treat as potential wrong-way event pending verification.",
        ]
        return TrafficEvent(
            event_id=_make_event_id("wrong_way_movement", tracking_id),
            camera_id=self.config.camera_id,
            event_type="wrong_way_movement",
            vehicle_id=tracking_id,
            vehicle_type=vehicle_type,
            timestamp=records[0].timestamp,
            duration=duration,
            confidence=conf,
            evidence=evidence,
            frame_refs=[records[0].frame_number, records[len(records) // 2].frame_number, records[-1].frame_number],
            evidence_bbox=records[len(records) // 2].bbox,
            source_video=source_video,
            severity_candidate=severity,
            uncertain=True,
        )
