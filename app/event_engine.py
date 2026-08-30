"""Rule-based event engine operating on temporal track state."""
from __future__ import annotations

from typing import Optional

from . import config
from .direction import (
    consistent_wrong_way,
    consistent_wrong_way_corrected,
    expected_cardinal,
    PerspectiveCorrector,
)
from .event_types import (
    INTRUSION,
    LINE_CROSSING,
    STATIONARY_VEHICLE,
    STOP_LINE_VIOLATION,
    WRONG_WAY,
    CandidateEvent,
    VALID_SIGNALS,
)
from .track_state import TrackState
from .zone_utils import CountingLine, RestrictedZone


def evaluate_intrusion(track: TrackState, zone: RestrictedZone, now: float) -> Optional[CandidateEvent]:
    inside = zone.contains(track.centroid)
    track.update_zone(inside, now)
    if not inside:
        return None
    dwell_ratio = min(1.0, track.dwell_time / max(config.MIN_DWELL_TIME_SECONDS, 1e-6))
    return CandidateEvent(
        event_type=INTRUSION,
        camera_id=track.camera_id,
        track_id=track.track_id,
        timestamp=now,
        vehicle_class=track.class_name,
        metadata={"zone": zone.name, "dwell_time": round(track.dwell_time, 3)},
        rule_confidence=0.85,
        temporal_consistency=dwell_ratio,
    )


def evaluate_line_crossing(
    track: TrackState,
    line: CountingLine,
    prev: tuple[float, float] | None,
    curr: tuple[float, float],
    now: float,
) -> Optional[CandidateEvent]:
    if prev is None or track.line_crossed:
        return None
    if not line.segment_crosses(prev, curr):
        return None
    track.line_crossed = True
    return CandidateEvent(
        event_type=LINE_CROSSING,
        camera_id=track.camera_id,
        track_id=track.track_id,
        timestamp=now,
        vehicle_class=track.class_name,
        metadata={"line": line.name, "prev": prev, "curr": curr},
        rule_confidence=0.9,
        temporal_consistency=min(1.0, track.age_seconds / max(config.MIN_TRACK_AGE_SECONDS, 1e-6)),
    )


def evaluate_wrong_way(
    track: TrackState, now: float, corrector: PerspectiveCorrector | None = None
) -> Optional[CandidateEvent]:
    if not config.WRONG_WAY_ENABLED:
        return None
    if track.class_id not in config.VEHICLE_CLASS_IDS:
        return None
    expected_name, expected_deg = expected_cardinal(
        config.EXPECTED_DIRECTION, config.EXPECTED_DIRECTION_DEG
    )
    ok, actual_deg, actual_cardinal = consistent_wrong_way_corrected(
        track.points(),
        expected_deg,
        config.WRONG_WAY_ANGLE_TOLERANCE_DEG,
        config.DIRECTION_CONFIRM_FRAMES,
        corrector=corrector,
    )
    if not ok:
        track.wrong_way_confirm = 0
        return None
    track.wrong_way_confirm += 1
    temporal = min(1.0, len(track.history) / max(config.DIRECTION_CONFIRM_FRAMES, 1))
    return CandidateEvent(
        event_type=WRONG_WAY,
        camera_id=track.camera_id,
        track_id=track.track_id,
        timestamp=now,
        vehicle_class=track.class_name,
        metadata={
            "actual_direction": actual_cardinal,
            "actual_heading_deg": actual_deg,
            "expected_direction": expected_name,
            "expected_heading_deg": expected_deg,
            "confirm_frames": config.DIRECTION_CONFIRM_FRAMES,
        },
        rule_confidence=0.8,
        temporal_consistency=temporal,
    )


def evaluate_stationary(track: TrackState, now: float) -> Optional[CandidateEvent]:
    if track.class_id not in config.VEHICLE_CLASS_IDS:
        return None
    duration = track.stationary_duration(
        now,
        config.STATIONARY_DISPLACEMENT_PX,
        window_s=max(1.0, config.STATIONARY_DURATION_SECONDS),
    )
    if duration < config.STATIONARY_DURATION_SECONDS:
        return None
    if track.age_seconds < max(config.MIN_TRACK_AGE_SECONDS, config.STATIONARY_DURATION_SECONDS * 0.5):
        return None
    temporal = min(1.0, duration / config.STATIONARY_DURATION_SECONDS)
    return CandidateEvent(
        event_type=STATIONARY_VEHICLE,
        camera_id=track.camera_id,
        track_id=track.track_id,
        timestamp=now,
        vehicle_class=track.class_name,
        metadata={
            "stationary_duration": round(duration, 3),
            "displacement_px": round(
                track.recent_displacement(config.STATIONARY_DURATION_SECONDS), 2
            ),
        },
        rule_confidence=0.75,
        temporal_consistency=temporal,
    )


def evaluate_stop_line(
    track: TrackState,
    stop_line: CountingLine,
    prev: tuple[float, float] | None,
    curr: tuple[float, float],
    signal: str,
    now: float,
) -> Optional[CandidateEvent]:
    signal = (signal or "UNKNOWN").upper()
    if signal not in VALID_SIGNALS:
        signal = "UNKNOWN"
    if signal != "RED":
        return None
    if track.class_id not in config.VEHICLE_CLASS_IDS:
        return None
    if prev is None or track.stop_line_crossed:
        return None
    if not stop_line.segment_crosses(prev, curr):
        return None
    track.stop_line_crossed = True
    return CandidateEvent(
        event_type=STOP_LINE_VIOLATION,
        camera_id=track.camera_id,
        track_id=track.track_id,
        timestamp=now,
        vehicle_class=track.class_name,
        metadata={
            "signal": signal,
            "line": stop_line.name,
            "prev": prev,
            "curr": curr,
        },
        rule_confidence=0.88,
        temporal_consistency=min(1.0, track.age_seconds / max(config.MIN_TRACK_AGE_SECONDS, 1e-6)),
    )
