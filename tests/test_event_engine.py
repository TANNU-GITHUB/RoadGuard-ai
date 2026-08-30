import time
import sys
from pathlib import Path

sys.path.append(str(Path(__file__).resolve().parent.parent))

from app.event_engine import (
    evaluate_intrusion,
    evaluate_line_crossing,
    evaluate_stationary,
    evaluate_stop_line,
    evaluate_wrong_way,
)
from app.event_types import (
    INTRUSION,
    LINE_CROSSING,
    STATIONARY_VEHICLE,
    STOP_LINE_VIOLATION,
    WRONG_WAY,
)
from app.track_state import TrackStore
from app.zone_utils import CountingLine, RestrictedZone
from app import config


def _vehicle_track(store: TrackStore, tid=1, now=1000.0, x=0.0, y=0.0, class_id=2):
    return store.update(
        track_id=tid,
        camera_id="CAM01",
        class_id=class_id,
        class_name="car",
        x=x,
        y=y,
        bbox=(x - 5, y - 5, x + 5, y + 5),
        confidence=0.9,
        now=now,
    )


def test_dwell_time_accumulates_in_zone():
    store = TrackStore()
    zone = RestrictedZone("z", [(0, 0), (20, 0), (20, 20), (0, 20)])
    t0 = 100.0
    track = _vehicle_track(store, x=5, y=5, now=t0)
    evaluate_intrusion(track, zone, t0)
    assert track.zone_inside is True
    assert track.dwell_time == 0
    track = _vehicle_track(store, x=6, y=6, now=t0 + 1.5)
    evaluate_intrusion(track, zone, t0 + 1.5)
    assert track.dwell_time == 1.5


def test_intrusion_none_outside_zone():
    store = TrackStore()
    zone = RestrictedZone("z", [(0, 0), (10, 0), (10, 10), (0, 10)])
    track = _vehicle_track(store, x=50, y=50, now=1.0)
    assert evaluate_intrusion(track, zone, 1.0) is None


def test_line_crossing_uses_prev_curr():
    store = TrackStore()
    line = CountingLine("L", (0, 5), (10, 5))
    track = _vehicle_track(store, x=2, y=0, now=1.0)
    assert evaluate_line_crossing(track, line, None, (2, 0), 1.0) is None
    ev = evaluate_line_crossing(track, line, (2, 0), (2, 10), 1.1)
    assert ev is not None
    assert ev.event_type == LINE_CROSSING
    assert evaluate_line_crossing(track, line, (2, 10), (2, 12), 1.2) is None


def test_wrong_way_not_from_single_frame(monkeypatch):
    monkeypatch.setattr(config, "WRONG_WAY_ENABLED", True)
    monkeypatch.setattr(config, "EXPECTED_DIRECTION", "east")
    monkeypatch.setattr(config, "EXPECTED_DIRECTION_DEG", 0.0)
    monkeypatch.setattr(config, "DIRECTION_CONFIRM_FRAMES", 6)
    store = TrackStore()
    now = 10.0
    track = _vehicle_track(store, x=100, y=50, now=now)
    assert evaluate_wrong_way(track, now) is None
    for i in range(12):
        track = _vehicle_track(store, x=100 - i * 6, y=50, now=now + i * 0.1)
    ev = evaluate_wrong_way(track, now + 2)
    assert ev is not None
    assert ev.event_type == WRONG_WAY
    assert ev.metadata["actual_direction"] == "west"
    assert ev.metadata["expected_direction"] == "east"


def test_stationary_requires_duration(monkeypatch):
    monkeypatch.setattr(config, "STATIONARY_DISPLACEMENT_PX", 12)
    monkeypatch.setattr(config, "STATIONARY_DURATION_SECONDS", 2.0)
    monkeypatch.setattr(config, "MIN_TRACK_AGE_SECONDS", 0.2)
    store = TrackStore()
    t0 = 50.0
    for i in range(8):
        track = _vehicle_track(store, x=10.0 + i * 0.2, y=10.0, now=t0 + i * 0.1)
    assert evaluate_stationary(track, t0 + 0.7) is None
    for i in range(20):
        track = _vehicle_track(store, x=10.1, y=10.1, now=t0 + 1.0 + i * 0.15)
    ev = evaluate_stationary(track, t0 + 1.0 + 19 * 0.15)
    assert ev is not None
    assert ev.event_type == STATIONARY_VEHICLE


def test_stop_line_only_on_red():
    store = TrackStore()
    line = CountingLine("stop", (0, 5), (20, 5))
    track = _vehicle_track(store, x=4, y=0, now=1.0)
    assert evaluate_stop_line(track, line, (4, 0), (4, 10), "GREEN", 1.1) is None
    assert evaluate_stop_line(track, line, (4, 0), (4, 10), "UNKNOWN", 1.1) is None
    ev = evaluate_stop_line(track, line, (4, 0), (4, 10), "RED", 1.2)
    assert ev is not None
    assert ev.event_type == STOP_LINE_VIOLATION
    assert ev.metadata["signal"] == "RED"


def test_stop_line_ignores_persons():
    store = TrackStore()
    line = CountingLine("stop", (0, 5), (20, 5))
    track = store.update(
        track_id=9,
        camera_id="CAM01",
        class_id=0,
        class_name="person",
        x=4,
        y=10,
        bbox=(0, 0, 8, 12),
        confidence=0.9,
        now=1.0,
    )
    assert evaluate_stop_line(track, line, (4, 0), (4, 10), "RED", 1.0) is None
