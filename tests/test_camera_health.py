from app.camera_health import DEGRADED, FROZEN, HEALTHY, OFFLINE, CameraHealthMonitor
from app import config
import time


def test_offline_when_source_unavailable():
    mon = CameraHealthMonitor("CAM01")
    mon.mark_source_unavailable()
    snap = mon.snapshot()
    assert snap["status"] == OFFLINE
    assert "source_unavailable" in snap["reasons"]


def test_healthy_after_frames(monkeypatch):
    monkeypatch.setattr(config, "LOW_FPS_THRESHOLD", 1.0)
    mon = CameraHealthMonitor("CAM01")
    mon.mark_opened()
    mon.mark_frame(1, fps=15.0)
    assert mon.snapshot()["status"] == HEALTHY


def test_frozen_on_repeated_hash(monkeypatch):
    monkeypatch.setattr(config, "FROZEN_FRAME_SECONDS", 0.0)
    mon = CameraHealthMonitor("CAM01")
    mon.mark_opened()
    mon.mark_frame(99, fps=12.0)
    mon.mark_frame(99, fps=12.0)
    assert mon.snapshot()["status"] == FROZEN


def test_degraded_low_fps(monkeypatch):
    monkeypatch.setattr(config, "LOW_FPS_THRESHOLD", 20.0)
    monkeypatch.setattr(config, "FROZEN_FRAME_SECONDS", 10.0)
    mon = CameraHealthMonitor("CAM01")
    mon.mark_opened()
    mon.mark_frame(1, fps=2.0)
    assert mon.snapshot()["status"] == DEGRADED
    assert "unusually_low_fps" in mon.snapshot()["reasons"]
