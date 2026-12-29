"""Central configuration and paths for RoadGuard AI."""

from __future__ import annotations

import os
from pathlib import Path
from typing import Dict, List, Tuple

BASE_DIR = Path(__file__).resolve().parent
DATA_DIR = BASE_DIR / "data"
MODELS_DIR = BASE_DIR / "models"
ADAPTERS_DIR = BASE_DIR / "adapters"
UPLOADS_DIR = BASE_DIR / "uploads"
OUTPUTS_DIR = BASE_DIR / "outputs"
FRAMES_DIR = OUTPUTS_DIR / "frames"
DB_PATH = Path(os.getenv("ROADGUARD_DB_PATH", str(BASE_DIR / "roadguard.db")))

for _d in (DATA_DIR, MODELS_DIR, ADAPTERS_DIR, UPLOADS_DIR, OUTPUTS_DIR, FRAMES_DIR):
    _d.mkdir(parents=True, exist_ok=True)

# COCO vehicle class mapping required by RoadGuard AI
VEHICLE_CLASS_MAP: Dict[int, str] = {
    2: "car",
    3: "motorcycle",
    5: "bus",
    7: "truck",
}
VEHICLE_CLASS_IDS: List[int] = sorted(VEHICLE_CLASS_MAP.keys())

# Detection & tracking defaults
YOLO_MODEL_NAME: str = os.getenv("ROADGUARD_YOLO_MODEL", "yolo11n.pt")
DEFAULT_CONF_THRESHOLD: float = float(os.getenv("ROADGUARD_CONF_THRESHOLD", "0.35"))
DEFAULT_CAMERA_ID: str = os.getenv("ROADGUARD_CAMERA_ID", "CAM-01")
ALLOWED_VIDEO_EXTENSIONS: Tuple[str, ...] = (".mp4", ".avi", ".mov")

# Traffic intelligence rule defaults
DEFAULT_RESTRICTED_ZONE_NORM: List[Tuple[float, float]] = [
    (0.05, 0.52),
    (0.42, 0.52),
    (0.48, 0.92),
    (0.05, 0.92),
]
DEFAULT_STATIONARY_MOVE_THRESHOLD_PX: float = 12.0
DEFAULT_STATIONARY_MIN_DURATION_SEC: float = 3.0
DEFAULT_EXPECTED_DIRECTION_DEG: float = 0.0  # 0 = moving right (+x), 90 = down (+y), 180 = left (-x), 270 = up (-y)
DEFAULT_WRONG_WAY_ANGLE_THRESHOLD_DEG: float = 125.0
DEFAULT_MIN_TRACK_OBSERVATIONS: int = 10

# Local SLM defaults (Apple Silicon MLX 4-bit)
SLM_MODEL_ID: str = os.getenv("ROADGUARD_SLM_MODEL", "mlx-community/Qwen2.5-3B-Instruct-4bit")
SLM_ADAPTER_PATH: str = os.getenv("ROADGUARD_SLM_ADAPTER_PATH", "")
SLM_MAX_TOKENS: int = int(os.getenv("ROADGUARD_SLM_MAX_TOKENS", "320"))
SLM_ENABLED: bool = os.getenv("ROADGUARD_SLM_ENABLED", "true").lower() in ("1", "true", "yes")
DEFAULT_ADAPTER_DIR: Path = ADAPTERS_DIR / "qwen25-3b-roadguard-lora"

# Deterministic baseline severity mapping by event type & vehicle class
BASE_SEVERITY_BY_EVENT: Dict[str, str] = {
    "restricted_zone_entry": "HIGH",
    "wrong_way_movement": "CRITICAL",
    "stationary_vehicle": "MEDIUM",
}
HEAVY_VEHICLE_TYPES = {"truck", "bus"}
