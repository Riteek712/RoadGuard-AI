"""Vehicle detection and tracking pipeline using YOLO11n + ByteTrack on Apple Silicon."""

from __future__ import annotations

import logging
import math
from dataclasses import dataclass
from pathlib import Path
from typing import Any, Callable, Dict, List, Optional, Tuple

import cv2
import numpy as np
import torch
from pydantic import BaseModel, Field

from config import (
    ALLOWED_VIDEO_EXTENSIONS,
    DEFAULT_CONF_THRESHOLD,
    FRAMES_DIR,
    VEHICLE_CLASS_IDS,
    VEHICLE_CLASS_MAP,
    YOLO_MODEL_NAME,
)

logger = logging.getLogger(__name__)


class VideoMetadata(BaseModel):
    """Basic metadata extracted from an uploaded traffic video."""

    path: str
    filename: str
    fps: float
    width: int
    height: int
    frame_count: int
    duration_sec: float


class DetectionRecord(BaseModel):
    """Structured single-vehicle observation for a single frame."""

    frame_number: int
    timestamp: float
    tracking_id: int
    class_id: int
    vehicle_type: str
    confidence: float = Field(ge=0.0, le=1.0)
    bbox: Tuple[float, float, float, float]  # (x1, y1, x2, y2)
    center: Tuple[float, float]  # (cx, cy)


@dataclass
class DetectionResult:
    """Outputs and aggregate statistics from processing a video."""

    metadata: VideoMetadata
    annotated_video_path: str
    detections: List[DetectionRecord]
    unique_vehicles: int
    vehicle_distribution: Dict[str, int]
    total_detections: int
    confidence_stats: Dict[str, float]
    tracks: Dict[int, List[DetectionRecord]]
    device_used: str


# Color palette (BGR for OpenCV) per vehicle class
_CLASS_COLORS: Dict[str, Tuple[int, int, int]] = {
    "car": (245, 198, 66),         # Amber-cyan accent
    "motorcycle": (130, 224, 170), # Soft green
    "bus": (255, 160, 80),         # Orange-blue
    "truck": (92, 107, 255),       # Coral red
}


def get_preferred_device() -> str:
    """Select MPS on Apple Silicon when available, otherwise CPU."""
    if torch.backends.mps.is_available():
        return "mps"
    return "cpu"


def validate_video_file(video_path: str | Path) -> Path:
    """Validate that a video path exists, has an allowed extension, and is readable."""
    path = Path(video_path)
    if not path.exists():
        raise FileNotFoundError(f"Video file not found: {path}")
    if path.suffix.lower() not in ALLOWED_VIDEO_EXTENSIONS:
        raise ValueError(
            f"Unsupported video format '{path.suffix}'. Allowed: {', '.join(ALLOWED_VIDEO_EXTENSIONS)}"
        )
    if path.stat().st_size == 0:
        raise ValueError(f"Video file is empty: {path}")
    return path


def extract_video_metadata(video_path: str | Path) -> VideoMetadata:
    """Extract FPS, resolution, frame count, and duration using OpenCV."""
    path = validate_video_file(video_path)
    cap = cv2.VideoCapture(str(path))
    try:
        if not cap.isOpened():
            raise ValueError(f"OpenCV could not open video file: {path}")
        fps = float(cap.get(cv2.CAP_PROP_FPS) or 0.0)
        if fps <= 0.0 or math.isnan(fps):
            fps = 25.0
        width = int(cap.get(cv2.CAP_PROP_FRAME_WIDTH))
        height = int(cap.get(cv2.CAP_PROP_FRAME_HEIGHT))
        frame_count = int(cap.get(cv2.CAP_PROP_FRAME_COUNT))
        if width <= 0 or height <= 0:
            raise ValueError(f"Invalid video dimensions ({width}x{height}) in {path}")
        duration_sec = round(frame_count / fps, 2) if frame_count > 0 else 0.0
        return VideoMetadata(
            path=str(path),
            filename=path.name,
            fps=round(fps, 2),
            width=width,
            height=height,
            frame_count=frame_count,
            duration_sec=duration_sec,
        )
    finally:
        cap.release()


def compute_detection_stats(detections: List[DetectionRecord]) -> Tuple[int, Dict[str, int], Dict[str, float]]:
    """Compute unique vehicle counts, class distribution, and confidence stats.

    Each tracking_id is counted once as a unique vehicle using its majority class label.
    """
    if not detections:
        return 0, {}, {"mean": 0.0, "min": 0.0, "max": 0.0, "median": 0.0, "std": 0.0}

    track_classes: Dict[int, Dict[str, int]] = {}
    confidences: List[float] = []

    for det in detections:
        confidences.append(det.confidence)
        per_class = track_classes.setdefault(det.tracking_id, {})
        per_class[det.vehicle_type] = per_class.get(det.vehicle_type, 0) + 1

    vehicle_distribution: Dict[str, int] = {}
    for _tid, counts in track_classes.items():
        majority_class = max(counts.items(), key=lambda kv: kv[1])[0]
        vehicle_distribution[majority_class] = vehicle_distribution.get(majority_class, 0) + 1

    arr = np.asarray(confidences, dtype=np.float64)
    confidence_stats = {
        "mean": round(float(np.mean(arr)), 4),
        "min": round(float(np.min(arr)), 4),
        "max": round(float(np.max(arr)), 4),
        "median": round(float(np.median(arr)), 4),
        "std": round(float(np.std(arr)), 4),
    }
    return len(track_classes), vehicle_distribution, confidence_stats


def _draw_restricted_zone(frame: np.ndarray, polygon_px: np.ndarray) -> None:
    overlay = frame.copy()
    cv2.fillPoly(overlay, [polygon_px], (45, 55, 220))
    cv2.addWeighted(overlay, 0.16, frame, 0.84, 0, frame)
    cv2.polylines(frame, [polygon_px], isClosed=True, color=(70, 90, 255), thickness=2)
    origin = polygon_px[0]
    cv2.putText(
        frame,
        "RESTRICTED ZONE",
        (int(origin[0]) + 6, max(20, int(origin[1]) + 20)),
        cv2.FONT_HERSHEY_SIMPLEX,
        0.55,
        (130, 145, 255),
        2,
        cv2.LINE_AA,
    )


def _draw_detection(frame: np.ndarray, det: DetectionRecord, trail: List[Tuple[float, float]]) -> None:
    x1, y1, x2, y2 = (int(v) for v in det.bbox)
    cx, cy = (int(v) for v in det.center)
    color = _CLASS_COLORS.get(det.vehicle_type, (200, 200, 200))

    # Draw trajectory tail
    if len(trail) > 1:
        pts = np.array([(int(px), int(py)) for px, py in trail[-25:]], dtype=np.int32).reshape((-1, 1, 2))
        cv2.polylines(frame, [pts], isClosed=False, color=color, thickness=2, lineType=cv2.LINE_AA)

    cv2.rectangle(frame, (x1, y1), (x2, y2), color, 2)
    cv2.circle(frame, (cx, cy), 3, color, -1)

    label = f"#{det.tracking_id} {det.vehicle_type.upper()} {det.confidence:.2f}"
    (tw, th), baseline = cv2.getTextSize(label, cv2.FONT_HERSHEY_SIMPLEX, 0.48, 1)
    top_y = max(y1, th + baseline + 6)
    cv2.rectangle(frame, (x1, top_y - th - baseline - 6), (x1 + tw + 8, top_y), color, -1)
    cv2.putText(
        frame,
        label,
        (x1 + 4, top_y - baseline - 3),
        cv2.FONT_HERSHEY_SIMPLEX,
        0.48,
        (15, 18, 24),
        1,
        cv2.LINE_AA,
    )


def save_evidence_frame(
    video_path: str | Path,
    frame_number: int,
    output_path: str | Path,
    highlight_bbox: Optional[Tuple[float, float, float, float]] = None,
    label: Optional[str] = None,
) -> Optional[str]:
    """Extract a single frame from a video and save it as a JPEG evidence snapshot."""
    cap = cv2.VideoCapture(str(video_path))
    try:
        if not cap.isOpened():
            return None
        cap.set(cv2.CAP_PROP_POS_FRAMES, max(0, frame_number))
        ok, frame = cap.read()
        if not ok or frame is None:
            return None
        if highlight_bbox is not None:
            x1, y1, x2, y2 = (int(v) for v in highlight_bbox)
            cv2.rectangle(frame, (x1, y1), (x2, y2), (0, 80, 255), 3)
            if label:
                cv2.putText(
                    frame,
                    label,
                    (x1, max(24, y1 - 8)),
                    cv2.FONT_HERSHEY_SIMPLEX,
                    0.65,
                    (0, 80, 255),
                    2,
                    cv2.LINE_AA,
                )
        out_path = Path(output_path)
        out_path.parent.mkdir(parents=True, exist_ok=True)
        cv2.imwrite(str(out_path), frame)
        return str(out_path)
    finally:
        cap.release()


def _create_video_writer(output_path: Path, fps: float, width: int, height: int) -> cv2.VideoWriter:
    """Create an MP4 VideoWriter, preferring H.264/avc1 for browser playback and falling back to mp4v."""
    for codec in ("avc1", "mp4v"):
        fourcc = cv2.VideoWriter_fourcc(*codec)
        writer = cv2.VideoWriter(str(output_path), fourcc, fps, (width, height))
        if writer.isOpened():
            return writer
    raise RuntimeError(f"Could not initialize VideoWriter for {output_path}")


class VehicleDetectorTracker:
    """Runs YOLO11n detection with ByteTrack tracking on traffic videos."""

    def __init__(
        self,
        model_name: str = YOLO_MODEL_NAME,
        conf_threshold: float = DEFAULT_CONF_THRESHOLD,
        device: Optional[str] = None,
    ) -> None:
        self.model_name = model_name
        self.conf_threshold = conf_threshold
        self.device = device or get_preferred_device()
        self._model: Any = None

    def _load_model(self) -> Any:
        if self._model is None:
            from ultralytics import YOLO

            logger.info("Loading YOLO model '%s' on device '%s'", self.model_name, self.device)
            self._model = YOLO(self.model_name)
        return self._model

    def process_video(
        self,
        video_path: str | Path,
        output_video_path: str | Path,
        restricted_zone_norm: Optional[List[Tuple[float, float]]] = None,
        progress_callback: Optional[Callable[[float, int, int], None]] = None,
        max_frames: Optional[int] = None,
    ) -> DetectionResult:
        """Stream frames through YOLO11n + ByteTrack and write an annotated video."""
        metadata = extract_video_metadata(video_path)
        model = self._load_model()

        out_path = Path(output_video_path)
        out_path.parent.mkdir(parents=True, exist_ok=True)

        polygon_px: Optional[np.ndarray] = None
        if restricted_zone_norm and len(restricted_zone_norm) >= 3:
            pts = [
                (int(x * metadata.width), int(y * metadata.height))
                for x, y in restricted_zone_norm
            ]
            polygon_px = np.array(pts, dtype=np.int32)

        cap = cv2.VideoCapture(str(metadata.path))
        writer: Optional[cv2.VideoWriter] = None

        detections: List[DetectionRecord] = []
        tracks: Dict[int, List[DetectionRecord]] = {}
        trails: Dict[int, List[Tuple[float, float]]] = {}

        total_expected = metadata.frame_count if metadata.frame_count > 0 else 1
        if max_frames is not None and max_frames > 0:
            total_expected = min(total_expected, max_frames)

        frame_idx = 0
        try:
            if not cap.isOpened():
                raise ValueError(f"Unable to open video: {metadata.path}")

            writer = _create_video_writer(out_path, metadata.fps, metadata.width, metadata.height)

            while True:
                ok, frame = cap.read()
                if not ok or frame is None:
                    break
                if max_frames is not None and frame_idx >= max_frames:
                    break

                results = model.track(
                    frame,
                    persist=True,
                    tracker="bytetrack.yaml",
                    classes=VEHICLE_CLASS_IDS,
                    conf=self.conf_threshold,
                    device=self.device,
                    verbose=False,
                )

                timestamp = round(frame_idx / metadata.fps, 3)

                if polygon_px is not None:
                    _draw_restricted_zone(frame, polygon_px)

                if results and results[0].boxes is not None and len(results[0].boxes) > 0:
                    boxes = results[0].boxes
                    xyxy_list = boxes.xyxy.cpu().numpy()
                    cls_list = boxes.cls.int().cpu().numpy()
                    conf_list = boxes.conf.cpu().numpy()
                    id_list = (
                        boxes.id.int().cpu().numpy()
                        if boxes.id is not None
                        else np.arange(1, len(xyxy_list) + 1) * -1
                    )

                    for xyxy, cls_id, conf, track_id in zip(xyxy_list, cls_list, conf_list, id_list):
                        cls_int = int(cls_id)
                        if cls_int not in VEHICLE_CLASS_MAP:
                            continue
                        x1, y1, x2, y2 = (float(v) for v in xyxy)
                        cx = round((x1 + x2) / 2.0, 2)
                        cy = round((y1 + y2) / 2.0, 2)
                        tid = int(track_id)
                        rec = DetectionRecord(
                            frame_number=frame_idx,
                            timestamp=timestamp,
                            tracking_id=tid,
                            class_id=cls_int,
                            vehicle_type=VEHICLE_CLASS_MAP[cls_int],
                            confidence=round(float(conf), 4),
                            bbox=(round(x1, 2), round(y1, 2), round(x2, 2), round(y2, 2)),
                            center=(cx, cy),
                        )
                        detections.append(rec)
                        tracks.setdefault(tid, []).append(rec)
                        trails.setdefault(tid, []).append((cx, cy))
                        _draw_detection(frame, rec, trails[tid])

                # HUD overlay
                cv2.putText(
                    frame,
                    f"ROADGUARD AI | Frame {frame_idx + 1} | t={timestamp:.1f}s | Active tracks: {len(tracks)}",
                    (12, 28),
                    cv2.FONT_HERSHEY_SIMPLEX,
                    0.6,
                    (230, 240, 255),
                    2,
                    cv2.LINE_AA,
                )

                writer.write(frame)
                frame_idx += 1

                if progress_callback is not None:
                    progress_callback(min(1.0, frame_idx / max(1, total_expected)), frame_idx, total_expected)
        finally:
            cap.release()
            if writer is not None:
                writer.release()

        unique_vehicles, vehicle_distribution, confidence_stats = compute_detection_stats(detections)

        return DetectionResult(
            metadata=metadata,
            annotated_video_path=str(out_path),
            detections=detections,
            unique_vehicles=unique_vehicles,
            vehicle_distribution=vehicle_distribution,
            total_detections=len(detections),
            confidence_stats=confidence_stats,
            tracks=tracks,
            device_used=self.device,
        )
