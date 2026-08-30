"""Explainable heuristic event confidence (not a learned probability)."""
from __future__ import annotations

from . import config
from .event_types import CandidateEvent
from .track_state import TrackState


def score_event(event: CandidateEvent, track: TrackState) -> CandidateEvent:
    det = track.mean_confidence()
    stab = track.tracking_stability()
    temporal = max(0.0, min(1.0, event.temporal_consistency))
    rule = max(0.0, min(1.0, event.rule_confidence))
    ocr = track.plate_confidence
    ocr_used = ocr is not None
    ocr_val = float(ocr) if ocr_used else 0.0

    w_det = config.W_DET_CONF
    w_stab = config.W_TRACK_STABILITY
    w_temp = config.W_TEMPORAL
    w_rule = config.W_RULE
    w_ocr = config.W_OCR if ocr_used else 0.0
    weight_sum = w_det + w_stab + w_temp + w_rule + w_ocr
    if weight_sum <= 0:
        weight_sum = 1.0

    final = (
        w_det * det + w_stab * stab + w_temp * temporal + w_rule * rule + w_ocr * ocr_val
    ) / weight_sum

    event.component_scores = {
        "detection_confidence": round(det, 4),
        "tracking_stability": round(stab, 4),
        "temporal_consistency": round(temporal, 4),
        "rule_confidence": round(rule, 4),
        "ocr_confidence": round(ocr_val, 4) if ocr_used else None,
        "weights": {
            "detection_confidence": w_det,
            "tracking_stability": w_stab,
            "temporal_consistency": w_temp,
            "rule_confidence": w_rule,
            "ocr_confidence": w_ocr,
        },
    }
    event.confidence = round(max(0.0, min(1.0, final)), 4)
    event.plate = track.plate_normalized
    event.plate_raw = track.plate_raw
    event.plate_confidence = track.plate_confidence
    return event
