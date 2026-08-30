"""Associate ANPR results with tracks and back-fill related events."""
from __future__ import annotations

from datetime import datetime, timezone

from .pipeline import AnprResult
from .. import db
from ..track_state import TrackState


def apply_anpr_to_track(track: TrackState, result: AnprResult) -> None:
    # Always keep the raw OCR string. Only promote normalized plate when validation allows.
    if result.raw_ocr:
        track.plate_raw = result.raw_ocr
    track.plate_confidence = result.ocr_confidence
    track.plate_valid = result.valid
    track.plate_validation_status = result.validation_status
    if result.valid and result.normalized_plate:
        track.plate_normalized = result.normalized_plate
        db.correlate_plate(
            track.camera_id,
            track.track_id,
            result.normalized_plate,
            result.raw_ocr,
            result.ocr_confidence,
        )
    now = datetime.now(timezone.utc).isoformat()
    db.upsert_observation(
        {
            "camera_id": track.camera_id,
            "track_id": track.track_id,
            "vehicle_class": track.class_name,
            "plate": track.plate_normalized,
            "plate_raw": track.plate_raw,
            "plate_confidence": track.plate_confidence,
            "plate_valid": track.plate_valid,
            "validation_status": track.plate_validation_status,
            "first_seen": datetime.fromtimestamp(track.first_seen, tz=timezone.utc).isoformat(),
            "last_seen": now,
        }
    )
