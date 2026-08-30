"""API tests with the detector mocked so they do not require a GPU or weights."""
import sys
from pathlib import Path

sys.path.append(str(Path(__file__).resolve().parent.parent))

from fastapi.testclient import TestClient

from app import config, db
from app.main import app


def test_health_and_metrics_without_yolo():
    client = TestClient(app)
    h = client.get("/health")
    assert h.status_code == 200
    assert h.json()["service"] == "RoadGuard-AI"
    m = client.get("/metrics")
    assert m.status_code == 200
    assert "fps" in m.json()


def test_config_roundtrip():
    client = TestClient(app)
    r = client.get("/api/config")
    assert r.status_code == 200
    assert "restricted_zone_points" in r.json()


def test_events_and_review(tmp_path, monkeypatch):
    monkeypatch.setattr(config, "DATABASE_PATH", str(tmp_path / "api.db"))
    db.reset_connection()
    eid = db.insert_event(
        {
            "event_type": "LINE_CROSSING",
            "camera_id": "CAM01",
            "track_id": 3,
            "pipeline_status": "CONFIRMED",
            "confidence": 0.6,
        }
    )
    client = TestClient(app)
    listed = client.get("/events", params={"event_type": "LINE_CROSSING"})
    assert listed.status_code == 200
    assert any(e["id"] == eid for e in listed.json())
    one = client.get(f"/events/{eid}")
    assert one.status_code == 200
    patched = client.patch(
        f"/events/{eid}/review",
        json={"review_status": "REVIEW_REQUIRED", "reason": "check plate"},
    )
    assert patched.status_code == 200
    assert patched.json()["review_status"] == "REVIEW_REQUIRED"
    assert patched.json()["pipeline_status"] == "CONFIRMED"
    missing = client.get("/events/999999")
    assert missing.status_code == 404
    db.reset_connection()


def test_cameras_and_analytics():
    client = TestClient(app)
    cams = client.get("/cameras")
    assert cams.status_code == 200
    summary = client.get("/analytics/summary")
    assert summary.status_code == 200
    assert "total_events" in summary.json()
    timeline = client.get("/analytics/timeline")
    assert timeline.status_code == 200


def test_register_video_rejects_escape():
    client = TestClient(app)
    r = client.post(
        "/videos",
        json={"camera_id": "CAMX", "source": "../outside.mp4"},
    )
    assert r.status_code == 400


def test_bad_review_payload():
    client = TestClient(app)
    r = client.patch("/events/1/review", json={"review_status": "NOPE"})
    assert r.status_code in (400, 404, 422)
