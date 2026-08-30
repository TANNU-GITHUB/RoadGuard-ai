import sys
from pathlib import Path

sys.path.append(str(Path(__file__).resolve().parent.parent))

from app.event_types import INTRUSION, PIPELINE_CONFIRMED, PIPELINE_SUPPRESSED
from app.pipeline import AnalyticsPipeline, ParsedDetection
from app.anpr.ocr import StubOcrEngine
from app.anpr.pipeline import AnprPipeline
from app import config, db
import numpy as np


def test_pipeline_emits_intrusion_with_temporal_state(tmp_path, monkeypatch):
    monkeypatch.setattr(config, "DATABASE_PATH", str(tmp_path / "t.db"))
    monkeypatch.setattr(config, "EVIDENCE_DIR", str(tmp_path / "ev"))
    monkeypatch.setattr(config, "RESTRICTED_ZONE_POINTS", [(0, 0), (100, 0), (100, 100), (0, 100)])
    monkeypatch.setattr(config, "COUNTING_LINE", ((0, 200), (100, 200)))
    monkeypatch.setattr(config, "STOP_LINE", ((0, 220), (100, 220)))
    monkeypatch.setattr(config, "MIN_TRACK_AGE_SECONDS", 0.2)
    monkeypatch.setattr(config, "MIN_DWELL_TIME_SECONDS", 0.2)
    monkeypatch.setattr(config, "MIN_EVENT_CONFIDENCE", 0.01)
    monkeypatch.setattr(config, "EVENT_COOLDOWN_SECONDS", 60.0)
    monkeypatch.setattr(config, "ANPR_ENABLED", False)
    monkeypatch.setattr(config, "WRONG_WAY_ENABLED", False)
    monkeypatch.setattr(config, "TRAFFIC_SIGNAL", "UNKNOWN")
    monkeypatch.setattr(config, "ALERTS_JSONL_ENABLED", False)
    db.reset_connection()

    pipe = AnalyticsPipeline(
        camera_id="CAM01",
        anpr=AnprPipeline(ocr_engine=StubOcrEngine()),
    )
    pipe._rebuild_geometry()
    frame = np.zeros((240, 320, 3), dtype=np.uint8)
    t0 = 1000.0
    confirmed = []
    for i in range(10):
        det = ParsedDetection(
            track_id=42,
            class_id=2,
            class_name="car",
            x=40,
            y=40,
            bbox=(20, 20, 60, 60),
            confidence=0.92,
        )
        out = pipe.process_detections(frame, [det], now=t0 + i * 0.1, camera_id="CAM01")
        confirmed.extend([e for e in out if e["pipeline_status"] == PIPELINE_CONFIRMED])
    assert any(e["event_type"] == INTRUSION for e in confirmed)
    # cooldown should suppress repeats
    later = pipe.process_detections(
        frame,
        [
            ParsedDetection(42, 2, "car", 40, 40, (20, 20, 60, 60), 0.92),
        ],
        now=t0 + 1.2,
        camera_id="CAM01",
    )
    assert all(
        e["event_type"] != INTRUSION or e["pipeline_status"] == PIPELINE_SUPPRESSED for e in later
    )
    stored = db.list_events(camera_id="CAM01")
    assert stored
    db.reset_connection()
