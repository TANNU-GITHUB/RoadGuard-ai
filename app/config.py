"""
Central configuration for RoadGuard AI.
Values can be overridden via environment variables or runtime_config.json.
"""
import json
import os
from pathlib import Path

PROJECT_ROOT = Path(__file__).resolve().parent.parent
CONFIG_OVERRIDE_FILE = PROJECT_ROOT / "runtime_config.json"


def _load_dotenv() -> None:
    path = PROJECT_ROOT / ".env"
    if not path.exists():
        return
    for raw in path.read_text(encoding="utf-8").splitlines():
        line = raw.strip()
        if not line or line.startswith("#") or "=" not in line:
            continue
        key, _, val = line.partition("=")
        os.environ.setdefault(key.strip(), val.strip().strip('"').strip("'"))


_load_dotenv()

DEFAULT_VIDEO = str(PROJECT_ROOT / "8698-213454544.mp4")

RESTRICTED_ZONE_POINTS = [(350, 680), (950, 680), (950, 920), (350, 920)]
COUNTING_LINE = ((150, 520), (1750, 520))
# Stop line defaults to the counting line unless overridden.
STOP_LINE = ((150, 560), (1750, 560))

DETECT_CLASSES = [0, 2, 3, 5, 7]
VEHICLE_CLASS_IDS = {2, 3, 5, 7}
CLASS_NAMES = {0: "person", 2: "car", 3: "motorcycle", 5: "bus", 7: "truck"}

CONFIDENCE_THRESHOLD = float(os.getenv("CONFIDENCE_THRESHOLD", "0.4"))
VIDEO_SOURCE = os.getenv("VIDEO_SOURCE", DEFAULT_VIDEO)
MODEL_WEIGHTS = os.getenv("MODEL_WEIGHTS", "yolov8n.pt")
IMGSZ = int(os.getenv("IMGSZ", "640"))
PLATE_MODEL_WEIGHTS = os.getenv("PLATE_MODEL_WEIGHTS", "")

CAMERA_ID = os.getenv("CAMERA_ID", "CAM01")
CAMERA_NAME = os.getenv("CAMERA_NAME", "Demo Intersection")
CAMERA_LOCATION = os.getenv("CAMERA_LOCATION", "demo")
EXPECTED_DIRECTION = os.getenv("EXPECTED_DIRECTION", "east")
EXPECTED_DIRECTION_DEG = float(os.getenv("EXPECTED_DIRECTION_DEG", "0"))
WRONG_WAY_ENABLED = os.getenv("WRONG_WAY_ENABLED", "true").lower() in ("1", "true", "yes")
TRAFFIC_SIGNAL = os.getenv("TRAFFIC_SIGNAL", "UNKNOWN").upper()

DATABASE_PATH = os.getenv("DATABASE_PATH", str(PROJECT_ROOT / "roadguard.db"))
EVIDENCE_DIR = os.getenv("EVIDENCE_DIR", str(PROJECT_ROOT / "evidence"))
ALERTS_JSONL_ENABLED = os.getenv("ALERTS_JSONL_ENABLED", "true").lower() in ("1", "true", "yes")
JSONL_PATH = os.getenv("JSONL_PATH", str(PROJECT_ROOT / "alerts.jsonl"))

ANPR_ENABLED = os.getenv("ANPR_ENABLED", "true").lower() in ("1", "true", "yes")
ANPR_INTERVAL_FRAMES = int(os.getenv("ANPR_INTERVAL_FRAMES", "15"))
OCR_ENGINE = os.getenv("OCR_ENGINE", "stub")
OCR_MIN_CONFIDENCE = float(os.getenv("OCR_MIN_CONFIDENCE", "0.45"))

API_HOST = os.getenv("API_HOST", "0.0.0.0")
API_PORT = int(os.getenv("API_PORT", "8000"))

# Temporal / event thresholds
MIN_TRACK_AGE_SECONDS = float(os.getenv("MIN_TRACK_AGE_SECONDS", "0.6"))
MIN_DWELL_TIME_SECONDS = float(os.getenv("MIN_DWELL_TIME_SECONDS", "0.4"))
STATIONARY_DISPLACEMENT_PX = float(os.getenv("STATIONARY_DISPLACEMENT_PX", "12"))
STATIONARY_DURATION_SECONDS = float(os.getenv("STATIONARY_DURATION_SECONDS", "3.0"))
DIRECTION_CONFIRM_FRAMES = int(os.getenv("DIRECTION_CONFIRM_FRAMES", "8"))
WRONG_WAY_ANGLE_TOLERANCE_DEG = float(os.getenv("WRONG_WAY_ANGLE_TOLERANCE_DEG", "90"))
EVENT_COOLDOWN_SECONDS = float(os.getenv("EVENT_COOLDOWN_SECONDS", "8.0"))

# Perspective correction: 4 source points (pixel) and 4 destination points (bird's-eye)
# Each is a JSON string like '[[x1,y1],[x2,y2],[x3,y3],[x4,y4]]'
_raw_persp_src = os.getenv("PERSPECTIVE_POINTS_SRC", "")
_raw_persp_dst = os.getenv("PERSPECTIVE_POINTS_DST", "")

def _parse_perspective(raw: str) -> list[list[float]]:
    if not raw.strip():
        return []
    try:
        import json as _json
        pts = _json.loads(raw)
        if isinstance(pts, list) and all(isinstance(p, (list, tuple)) and len(p) == 2 for p in pts):
            return [[float(p[0]), float(p[1])] for p in pts]
    except Exception:
        pass
    return []

PERSPECTIVE_POINTS_SRC: list[list[float]] = _parse_perspective(_raw_persp_src)
PERSPECTIVE_POINTS_DST: list[list[float]] = _parse_perspective(_raw_persp_dst)
MIN_EVENT_CONFIDENCE = float(os.getenv("MIN_EVENT_CONFIDENCE", "0.35"))
TRACK_HISTORY_LENGTH = int(os.getenv("TRACK_HISTORY_LENGTH", "64"))
TRACK_STALE_SECONDS = float(os.getenv("TRACK_STALE_SECONDS", "2.5"))

# Camera health
FRAME_TIMEOUT_SECONDS = float(os.getenv("FRAME_TIMEOUT_SECONDS", "3.0"))
FROZEN_FRAME_SECONDS = float(os.getenv("FROZEN_FRAME_SECONDS", "2.0"))
LOW_FPS_THRESHOLD = float(os.getenv("LOW_FPS_THRESHOLD", "5.0"))

# Confidence weights (heuristic, must sum conceptually to 1)
W_DET_CONF = float(os.getenv("W_DET_CONF", "0.30"))
W_TRACK_STABILITY = float(os.getenv("W_TRACK_STABILITY", "0.20"))
W_TEMPORAL = float(os.getenv("W_TEMPORAL", "0.25"))
W_RULE = float(os.getenv("W_RULE", "0.15"))
W_OCR = float(os.getenv("W_OCR", "0.10"))


def _parse_points(raw):
    return [tuple(p) for p in raw]


def _apply_overrides(data: dict) -> None:
    global RESTRICTED_ZONE_POINTS, COUNTING_LINE, STOP_LINE, CONFIDENCE_THRESHOLD
    global VIDEO_SOURCE, TRAFFIC_SIGNAL, EXPECTED_DIRECTION, EXPECTED_DIRECTION_DEG
    global CAMERA_ID, WRONG_WAY_ENABLED, ANPR_ENABLED
    global PERSPECTIVE_POINTS_SRC, PERSPECTIVE_POINTS_DST
    if "restricted_zone_points" in data:
        RESTRICTED_ZONE_POINTS = _parse_points(data["restricted_zone_points"])
    if "counting_line" in data:
        cl = data["counting_line"]
        COUNTING_LINE = (tuple(cl[0]), tuple(cl[1]))
    if "stop_line" in data:
        sl = data["stop_line"]
        STOP_LINE = (tuple(sl[0]), tuple(sl[1]))
    if "confidence_threshold" in data:
        CONFIDENCE_THRESHOLD = float(data["confidence_threshold"])
    if "video_source" in data:
        VIDEO_SOURCE = data["video_source"]
    if "traffic_signal" in data:
        TRAFFIC_SIGNAL = str(data["traffic_signal"]).upper()
    if "expected_direction" in data:
        EXPECTED_DIRECTION = str(data["expected_direction"]).lower()
    if "expected_direction_deg" in data:
        EXPECTED_DIRECTION_DEG = float(data["expected_direction_deg"])
    if "camera_id" in data:
        CAMERA_ID = str(data["camera_id"])
    if "wrong_way_enabled" in data:
        WRONG_WAY_ENABLED = bool(data["wrong_way_enabled"])
    if "anpr_enabled" in data:
        ANPR_ENABLED = bool(data["anpr_enabled"])
    if "perspective_src" in data:
        PERSPECTIVE_POINTS_SRC = _parse_points(data["perspective_src"])
    if "perspective_dst" in data:
        PERSPECTIVE_POINTS_DST = _parse_points(data["perspective_dst"])


def load_runtime_overrides() -> None:
    if CONFIG_OVERRIDE_FILE.exists():
        with open(CONFIG_OVERRIDE_FILE) as f:
            _apply_overrides(json.load(f))


def save_runtime_overrides() -> None:
    data = {
        "restricted_zone_points": RESTRICTED_ZONE_POINTS,
        "counting_line": [list(COUNTING_LINE[0]), list(COUNTING_LINE[1])],
        "stop_line": [list(STOP_LINE[0]), list(STOP_LINE[1])],
        "confidence_threshold": CONFIDENCE_THRESHOLD,
        "video_source": str(VIDEO_SOURCE),
        "traffic_signal": TRAFFIC_SIGNAL,
        "expected_direction": EXPECTED_DIRECTION,
        "expected_direction_deg": EXPECTED_DIRECTION_DEG,
        "camera_id": CAMERA_ID,
        "wrong_way_enabled": WRONG_WAY_ENABLED,
        "anpr_enabled": ANPR_ENABLED,
        "perspective_src": PERSPECTIVE_POINTS_SRC,
        "perspective_dst": PERSPECTIVE_POINTS_DST,
    }
    with open(CONFIG_OVERRIDE_FILE, "w") as f:
        json.dump(data, f, indent=2)


def as_dict() -> dict:
    return {
        "restricted_zone_points": RESTRICTED_ZONE_POINTS,
        "counting_line": [list(COUNTING_LINE[0]), list(COUNTING_LINE[1])],
        "stop_line": [list(STOP_LINE[0]), list(STOP_LINE[1])],
        "confidence_threshold": CONFIDENCE_THRESHOLD,
        "video_source": str(VIDEO_SOURCE),
        "model_weights": MODEL_WEIGHTS,
        "imgsz": IMGSZ,
        "detect_classes": DETECT_CLASSES,
        "camera_id": CAMERA_ID,
        "camera_name": CAMERA_NAME,
        "traffic_signal": TRAFFIC_SIGNAL,
        "expected_direction": EXPECTED_DIRECTION,
        "expected_direction_deg": EXPECTED_DIRECTION_DEG,
        "wrong_way_enabled": WRONG_WAY_ENABLED,
        "anpr_enabled": ANPR_ENABLED,
        "min_track_age_seconds": MIN_TRACK_AGE_SECONDS,
        "min_dwell_time_seconds": MIN_DWELL_TIME_SECONDS,
        "stationary_duration_seconds": STATIONARY_DURATION_SECONDS,
        "event_cooldown_seconds": EVENT_COOLDOWN_SECONDS,
        "min_event_confidence": MIN_EVENT_CONFIDENCE,
        "ocr_engine": OCR_ENGINE,
        "perspective_src": PERSPECTIVE_POINTS_SRC,
        "perspective_dst": PERSPECTIVE_POINTS_DST,
    }


load_runtime_overrides()
