"""Evidence image generation for confirmed events."""
from __future__ import annotations

from datetime import datetime, timezone
from pathlib import Path

import cv2
import numpy as np

from . import config
from .event_types import CandidateEvent
from .track_state import TrackState


def _safe_component(value: str) -> str:
    return "".join(ch if ch.isalnum() or ch in ("-", "_") else "_" for ch in value)


def evidence_filename(event: CandidateEvent, when: datetime) -> str:
    stamp = when.strftime("%Y%m%dT%H%M%S")
    return (
        f"{_safe_component(event.camera_id)}_{stamp}"
        f"_TRACK{event.track_id}_{_safe_component(event.event_type)}.jpg"
    )


def render_evidence(frame: np.ndarray, event: CandidateEvent, track: TrackState) -> np.ndarray:
    out = frame.copy()
    x1, y1, x2, y2 = [int(v) for v in track.bbox]
    cv2.rectangle(out, (x1, y1), (x2, y2), (0, 255, 255), 2)
    ts = datetime.fromtimestamp(event.timestamp, tz=timezone.utc).strftime("%Y-%m-%d %H:%M:%S UTC")
    heading, _ = track.heading()
    plate = track.plate_normalized or track.plate_raw or "-"
    lines = [
        f"{event.event_type}  conf={event.confidence:.2f}",
        f"cam={event.camera_id}  track={event.track_id}  class={track.class_name}",
        f"{ts}",
        f"plate={plate}",
    ]
    if event.event_type == "WRONG_WAY":
        lines.append(
            f"dir={event.metadata.get('actual_direction')} "
            f"expected={event.metadata.get('expected_direction')}"
        )
    elif heading is not None:
        lines.append(f"heading={heading:.0f} deg")
    y = max(24, y1 - 10)
    for i, text in enumerate(lines):
        yy = y + i * 18
        cv2.putText(out, text, (max(8, x1), yy), cv2.FONT_HERSHEY_SIMPLEX, 0.5, (0, 0, 0), 3)
        cv2.putText(out, text, (max(8, x1), yy), cv2.FONT_HERSHEY_SIMPLEX, 0.5, (0, 255, 255), 1)
    return out


def save_evidence(frame: np.ndarray, event: CandidateEvent, track: TrackState) -> str:
    directory = Path(config.EVIDENCE_DIR)
    directory.mkdir(parents=True, exist_ok=True)
    when = datetime.fromtimestamp(event.timestamp, tz=timezone.utc)
    path = directory / evidence_filename(event, when)
    annotated = render_evidence(frame, event, track)
    cv2.imwrite(str(path), annotated, [cv2.IMWRITE_JPEG_QUALITY, 90])
    event.evidence_path = str(path)
    return str(path)
