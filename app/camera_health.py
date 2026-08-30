"""Lightweight camera / stream health monitoring."""
from __future__ import annotations

import time
from dataclasses import dataclass, field

from . import config

HEALTHY = "HEALTHY"
DEGRADED = "DEGRADED"
OFFLINE = "OFFLINE"
FROZEN = "FROZEN"


@dataclass
class CameraHealthMonitor:
    camera_id: str
    last_frame_at: float = 0.0
    last_ok_decode_at: float = 0.0
    last_frame_hash: int | None = None
    frozen_since: float | None = None
    source_open: bool = False
    decode_failures: int = 0
    timeouts: int = 0
    status: str = OFFLINE
    reasons: list[str] = field(default_factory=list)
    fps: float = 0.0

    def mark_opened(self) -> None:
        self.source_open = True
        self.last_ok_decode_at = time.time()

    def mark_source_unavailable(self) -> None:
        self.source_open = False
        self.status = OFFLINE
        self.reasons = ["source_unavailable"]

    def mark_decode_failure(self) -> None:
        self.decode_failures += 1
        self._recompute()

    def mark_timeout(self) -> None:
        self.timeouts += 1
        self._recompute()

    def mark_frame(self, frame_hash: int, fps: float) -> None:
        now = time.time()
        self.last_frame_at = now
        self.last_ok_decode_at = now
        self.fps = fps
        if self.last_frame_hash is not None and frame_hash == self.last_frame_hash:
            if self.frozen_since is None:
                self.frozen_since = now
        else:
            self.frozen_since = None
        self.last_frame_hash = frame_hash
        self._recompute()

    def _recompute(self) -> None:
        now = time.time()
        reasons: list[str] = []
        if not self.source_open:
            self.status = OFFLINE
            self.reasons = ["source_unavailable"]
            return
        if self.last_ok_decode_at and (now - self.last_ok_decode_at) > config.FRAME_TIMEOUT_SECONDS:
            reasons.append("frame_timeout")
        if self.frozen_since and (now - self.frozen_since) >= config.FROZEN_FRAME_SECONDS:
            self.status = FROZEN
            self.reasons = ["frozen_stream"]
            return
        if self.decode_failures > 0:
            reasons.append("decoding_failures")
        if 0 < self.fps < config.LOW_FPS_THRESHOLD:
            reasons.append("unusually_low_fps")
        if "frame_timeout" in reasons:
            self.status = OFFLINE
        elif reasons:
            self.status = DEGRADED
        else:
            self.status = HEALTHY
        self.reasons = reasons

    def snapshot(self) -> dict:
        self._recompute()
        return {
            "camera_id": self.camera_id,
            "status": self.status,
            "reasons": list(self.reasons),
            "fps": self.fps,
            "source_open": self.source_open,
            "decode_failures": self.decode_failures,
            "timeouts": self.timeouts,
            "last_frame_at": self.last_frame_at,
        }
