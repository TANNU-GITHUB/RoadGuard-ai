import sys
from pathlib import Path

sys.path.append(str(Path(__file__).resolve().parent.parent))

from app import config, db
from app.event_types import REVIEW_CONFIRMED


def test_event_review_keeps_pipeline_status(tmp_path, monkeypatch):
    monkeypatch.setattr(config, "DATABASE_PATH", str(tmp_path / "db.sqlite"))
    db.reset_connection()
    eid = db.insert_event(
        {
            "event_type": "WRONG_WAY",
            "camera_id": "CAM01",
            "track_id": 7,
            "vehicle_class": "car",
            "pipeline_status": "CONFIRMED",
            "confidence": 0.7,
            "metadata": {"actual_direction": "west"},
            "component_scores": {"rule_confidence": 0.8},
        }
    )
    updated = db.review_event(eid, "REJECTED", "false positive")
    assert updated["pipeline_status"] == "CONFIRMED"
    assert updated["review_status"] == "REJECTED"
    assert updated["review_reason"] == "false positive"
    assert updated["review_timestamp"]
    human_ok = db.review_event(eid, REVIEW_CONFIRMED, "operator agrees")
    assert human_ok["review_status"] == "CONFIRMED"
    db.reset_connection()


def test_camera_crud(tmp_path, monkeypatch):
    monkeypatch.setattr(config, "DATABASE_PATH", str(tmp_path / "db.sqlite"))
    db.reset_connection()
    cam = db.upsert_camera(
        {
            "id": "CAM02",
            "name": "North",
            "source": "demo.mp4",
            "location": "gate",
            "expected_direction": "south",
            "expected_direction_deg": 270,
            "enabled": True,
        }
    )
    assert cam["id"] == "CAM02"
    assert db.get_camera("CAM02")["location"] == "gate"
    assert any(c["id"] == "CAM02" for c in db.list_cameras())
    db.reset_connection()
