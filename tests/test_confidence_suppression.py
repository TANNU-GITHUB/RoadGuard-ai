import sys
from pathlib import Path

sys.path.append(str(Path(__file__).resolve().parent.parent))

from app.confidence import score_event
from app.event_types import INTRUSION, PIPELINE_CONFIRMED, PIPELINE_SUPPRESSED, CandidateEvent
from app.suppression import DUPLICATE_EVENT, TRACK_TOO_SHORT, suppress
from app.track_state import TrackStore
from app import config


def _track(age=2.0, conf=0.9):
    store = TrackStore()
    t0 = 10.0
    steps = 12
    for i in range(steps):
        track = store.update(
            track_id=1,
            camera_id="CAM01",
            class_id=2,
            class_name="car",
            x=10 + i * 3,
            y=10,
            bbox=(5, 5, 20, 20),
            confidence=conf,
            now=t0 + (age * i / max(steps - 1, 1)),
        )
    return track


def _event(track, now):
    return CandidateEvent(
        event_type=INTRUSION,
        camera_id="CAM01",
        track_id=track.track_id,
        timestamp=now,
        vehicle_class="car",
        rule_confidence=0.8,
        temporal_consistency=0.9,
    )


def test_confidence_has_components_and_final():
    track = _track()
    ev = score_event(_event(track, track.last_seen), track)
    assert "detection_confidence" in ev.component_scores
    assert "tracking_stability" in ev.component_scores
    assert 0 <= ev.confidence <= 1


def test_suppress_short_track(monkeypatch):
    monkeypatch.setattr(config, "MIN_TRACK_AGE_SECONDS", 10.0)
    track = _track(age=0.2)
    ev = score_event(_event(track, track.last_seen), track)
    out = suppress(ev, track, track.last_seen)
    assert out.pipeline_status == PIPELINE_SUPPRESSED
    assert out.suppression_reason == TRACK_TOO_SHORT


def test_cooldown_duplicate(monkeypatch):
    monkeypatch.setattr(config, "MIN_TRACK_AGE_SECONDS", 0.1)
    monkeypatch.setattr(config, "EVENT_COOLDOWN_SECONDS", 30.0)
    monkeypatch.setattr(config, "MIN_EVENT_CONFIDENCE", 0.01)
    track = _track(age=3.0)
    now = track.last_seen
    ev = score_event(_event(track, now), track)
    first = suppress(ev, track, now)
    assert first.pipeline_status == PIPELINE_CONFIRMED
    track.record_event(INTRUSION, now, {})
    ev2 = score_event(_event(track, now + 1), track)
    second = suppress(ev2, track, now + 1)
    assert second.pipeline_status == PIPELINE_SUPPRESSED
    assert second.suppression_reason == DUPLICATE_EVENT
