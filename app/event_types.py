"""Event type constants and candidate event dataclass."""
from __future__ import annotations

from dataclasses import dataclass, field
from typing import Any, Optional

INTRUSION = "INTRUSION"
LINE_CROSSING = "LINE_CROSSING"
WRONG_WAY = "WRONG_WAY"
STATIONARY_VEHICLE = "STATIONARY_VEHICLE"
STOP_LINE_VIOLATION = "STOP_LINE_VIOLATION"

# Backward-compatible aliases used by the original dashboard/JSONL.
LEGACY_TYPES = {
    INTRUSION: "intrusion",
    LINE_CROSSING: "line_crossing",
}

PIPELINE_DETECTED = "DETECTED"
PIPELINE_CONFIRMED = "CONFIRMED"
PIPELINE_SUPPRESSED = "SUPPRESSED"

REVIEW_UNREVIEWED = "UNREVIEWED"
REVIEW_CONFIRMED = "CONFIRMED"
REVIEW_REJECTED = "REJECTED"
REVIEW_REQUIRED = "REVIEW_REQUIRED"

VALID_SIGNALS = {"RED", "GREEN", "AMBER", "UNKNOWN"}


@dataclass
class CandidateEvent:
    event_type: str
    camera_id: str
    track_id: int
    timestamp: float
    vehicle_class: str
    metadata: dict[str, Any] = field(default_factory=dict)
    rule_confidence: float = 0.7
    temporal_consistency: float = 0.5
    plate: Optional[str] = None
    plate_raw: Optional[str] = None
    plate_confidence: Optional[float] = None
    evidence_path: Optional[str] = None
    pipeline_status: str = PIPELINE_DETECTED
    suppression_reason: Optional[str] = None
    component_scores: dict[str, float] = field(default_factory=dict)
    confidence: float = 0.0
