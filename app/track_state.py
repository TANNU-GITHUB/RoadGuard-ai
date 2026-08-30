"""Persistent per-track temporal state. Decisions should use this, not a single frame."""
from __future__ import annotations

import time
from collections import deque
from dataclasses import dataclass, field
from typing import Any, Deque, Optional

from . import config
from .direction import estimate_heading, window_displacement


@dataclass
class Sample:
    t: float
    x: float
    y: float
    conf: float
    bbox: tuple[float, float, float, float]
    class_id: int
    class_name: str


@dataclass
class TrackState:
    track_id: int
    class_id: int
    class_name: str
    camera_id: str
    first_seen: float
    last_seen: float
    history: Deque[Sample] = field(default_factory=lambda: deque(maxlen=config.TRACK_HISTORY_LENGTH))
    zone_inside: bool = False
    zone_enter_time: Optional[float] = None
    dwell_time: float = 0.0
    stationary_since: Optional[float] = None
    event_history: list[dict[str, Any]] = field(default_factory=list)
    last_event_at: dict[str, float] = field(default_factory=dict)
    plate_raw: Optional[str] = None
    plate_normalized: Optional[str] = None
    plate_confidence: Optional[float] = None
    plate_valid: Optional[bool] = None
    plate_validation_status: str = "UNKNOWN"
    line_crossed: bool = False
    stop_line_crossed: bool = False
    wrong_way_confirm: int = 0

    @property
    def age_seconds(self) -> float:
        return max(0.0, self.last_seen - self.first_seen)

    @property
    def centroid(self) -> tuple[float, float]:
        s = self.history[-1]
        return (s.x, s.y)

    @property
    def bbox(self) -> tuple[float, float, float, float]:
        return self.history[-1].bbox

    @property
    def last_confidence(self) -> float:
        return self.history[-1].conf if self.history else 0.0

    def points(self) -> list[tuple[float, float]]:
        return [(s.x, s.y) for s in self.history]

    def confidence_history(self) -> list[float]:
        return [s.conf for s in self.history]

    def mean_confidence(self) -> float:
        vals = self.confidence_history()
        return sum(vals) / len(vals) if vals else 0.0

    def heading(self) -> tuple[float | None, float]:
        return estimate_heading(self.points(), min_points=4)

    def recent_displacement(self, seconds: float) -> float:
        if not self.history:
            return 0.0
        cutoff = self.last_seen - seconds
        pts = [(s.x, s.y) for s in self.history if s.t >= cutoff]
        if len(pts) < 2:
            pts = self.points()[-8:]
        return window_displacement(pts)

    def tracking_stability(self) -> float:
        """Heuristic 0-1: longer, smoother tracks score higher."""
        n = len(self.history)
        if n < 3:
            return 0.15
        age_score = min(1.0, self.age_seconds / 2.0)
        pts = self.points()
        step_lens = [
            ((pts[i][0] - pts[i - 1][0]) ** 2 + (pts[i][1] - pts[i - 1][1]) ** 2) ** 0.5
            for i in range(1, len(pts))
        ]
        mean_step = sum(step_lens) / len(step_lens)
        # Very jumpy (ID flicker) or empty motion both reduce stability slightly.
        jump_penalty = 0.0 if mean_step < 80 else min(0.4, (mean_step - 80) / 200)
        return max(0.05, min(1.0, 0.4 + 0.6 * age_score - jump_penalty))

    def stationary_duration(self, now: float, disp_threshold: float, window_s: float) -> float:
        disp = self.recent_displacement(window_s)
        if disp <= disp_threshold:
            if self.stationary_since is None:
                self.stationary_since = now
            return now - self.stationary_since
        self.stationary_since = None
        return 0.0

    def update_zone(self, inside: bool, now: float) -> None:
        if inside:
            if not self.zone_inside:
                self.zone_enter_time = now
            self.zone_inside = True
            if self.zone_enter_time is not None:
                self.dwell_time = now - self.zone_enter_time
        else:
            self.zone_inside = False
            self.zone_enter_time = None
            self.dwell_time = 0.0

    def cooldown_ok(self, event_type: str, now: float, cooldown: float) -> bool:
        last = self.last_event_at.get(event_type)
        if last is None:
            return True
        return (now - last) >= cooldown

    def record_event(self, event_type: str, now: float, payload: dict[str, Any]) -> None:
        self.last_event_at[event_type] = now
        self.event_history.append({"type": event_type, "t": now, **payload})

    def as_dict(self) -> dict[str, Any]:
        heading, disp = self.heading()
        return {
            "track_id": self.track_id,
            "class": self.class_name,
            "camera_id": self.camera_id,
            "first_seen": self.first_seen,
            "last_seen": self.last_seen,
            "age_seconds": round(self.age_seconds, 3),
            "dwell_time": round(self.dwell_time, 3),
            "zone_inside": self.zone_inside,
            "heading_deg": heading,
            "displacement_px": round(disp, 2),
            "trajectory": self.points()[-20:],
            "event_history": self.event_history[-10:],
            "confidence_history": [round(c, 3) for c in self.confidence_history()[-20:]],
            "plate_raw": self.plate_raw,
            "plate": self.plate_normalized,
            "plate_confidence": self.plate_confidence,
            "plate_valid": self.plate_valid,
            "mean_confidence": round(self.mean_confidence(), 3),
        }


class TrackStore:
    def __init__(self, stale_seconds: float | None = None):
        self.tracks: dict[int, TrackState] = {}
        self.stale_seconds = stale_seconds if stale_seconds is not None else config.TRACK_STALE_SECONDS

    def update(
        self,
        *,
        track_id: int,
        camera_id: str,
        class_id: int,
        class_name: str,
        x: float,
        y: float,
        bbox: tuple[float, float, float, float],
        confidence: float,
        now: float | None = None,
    ) -> TrackState:
        now = time.time() if now is None else now
        st = self.tracks.get(track_id)
        if st is None:
            st = TrackState(
                track_id=track_id,
                class_id=class_id,
                class_name=class_name,
                camera_id=camera_id,
                first_seen=now,
                last_seen=now,
            )
            self.tracks[track_id] = st
        st.class_id = class_id
        st.class_name = class_name
        st.last_seen = now
        st.history.append(
            Sample(t=now, x=x, y=y, conf=confidence, bbox=bbox, class_id=class_id, class_name=class_name)
        )
        return st

    def prune(self, now: float | None = None) -> None:
        now = time.time() if now is None else now
        dead = [tid for tid, st in self.tracks.items() if now - st.last_seen > self.stale_seconds]
        for tid in dead:
            del self.tracks[tid]

    def get(self, track_id: int) -> TrackState | None:
        return self.tracks.get(track_id)

    def clear(self) -> None:
        self.tracks.clear()
