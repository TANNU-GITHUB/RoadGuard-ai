"""Dedicated false-positive suppression layer with recorded reasons."""
from __future__ import annotations

from . import config
from .event_types import (
    PIPELINE_CONFIRMED,
    PIPELINE_DETECTED,
    PIPELINE_SUPPRESSED,
    CandidateEvent,
)
from .track_state import TrackState

TRACK_TOO_SHORT = "TRACK_TOO_SHORT"
LOW_CONFIDENCE = "LOW_CONFIDENCE"
INSUFFICIENT_TEMPORAL_CONSISTENCY = "INSUFFICIENT_TEMPORAL_CONSISTENCY"
DUPLICATE_EVENT = "DUPLICATE_EVENT"
LOW_DETECTION_CONFIDENCE = "LOW_DETECTION_CONFIDENCE"
UNSTABLE_TRACK = "UNSTABLE_TRACK"
INSUFFICIENT_DWELL = "INSUFFICIENT_DWELL"
INSUFFICIENT_MOVEMENT_CONSISTENCY = "INSUFFICIENT_MOVEMENT_CONSISTENCY"
LOW_OCR_CONFIDENCE = "LOW_OCR_CONFIDENCE"


def suppress(
    event: CandidateEvent,
    track: TrackState,
    now: float,
    *,
    require_dwell: bool = False,
    require_ocr: bool = False,
) -> CandidateEvent:
    event.pipeline_status = PIPELINE_DETECTED

    if track.age_seconds < config.MIN_TRACK_AGE_SECONDS:
        return _drop(event, TRACK_TOO_SHORT)

    if not track.cooldown_ok(event.event_type, now, config.EVENT_COOLDOWN_SECONDS):
        return _drop(event, DUPLICATE_EVENT)

    if track.mean_confidence() < config.CONFIDENCE_THRESHOLD * 0.75:
        return _drop(event, LOW_DETECTION_CONFIDENCE)

    if track.tracking_stability() < 0.25:
        return _drop(event, UNSTABLE_TRACK)

    if event.temporal_consistency < 0.35:
        return _drop(event, INSUFFICIENT_TEMPORAL_CONSISTENCY)

    if require_dwell and track.dwell_time < config.MIN_DWELL_TIME_SECONDS:
        return _drop(event, INSUFFICIENT_DWELL)

    if event.confidence < config.MIN_EVENT_CONFIDENCE:
        return _drop(event, LOW_CONFIDENCE)

    if require_ocr:
        if track.plate_confidence is None or track.plate_confidence < config.OCR_MIN_CONFIDENCE:
            return _drop(event, LOW_OCR_CONFIDENCE)

    event.pipeline_status = PIPELINE_CONFIRMED
    event.suppression_reason = None
    return event


def _drop(event: CandidateEvent, reason: str) -> CandidateEvent:
    event.pipeline_status = PIPELINE_SUPPRESSED
    event.suppression_reason = reason
    return event
