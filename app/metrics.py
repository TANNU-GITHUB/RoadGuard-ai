"""Runtime observability: rolling FPS, latency, and event counters."""
import time
from collections import deque


class RuntimeMetrics:
    def __init__(self, window: int = 30):
        self._frame_times: deque[float] = deque(maxlen=window)
        self._latencies: deque[float] = deque(maxlen=120)
        self.intrusion_count = 0
        self.line_crossing_count = 0
        self.event_counts: dict[str, int] = {}
        self.suppressed_count = 0
        self.total_frames = 0
        self.ocr_attempts = 0
        self.ocr_valid = 0
        self.started_at = time.time()

    def record_frame(self, latency_ms: float | None = None) -> None:
        now = time.time()
        self._frame_times.append(now)
        self.total_frames += 1
        if latency_ms is not None:
            self._latencies.append(latency_ms)

    def record_alert(self, alert_type: str) -> None:
        if alert_type in ("intrusion", "INTRUSION"):
            self.intrusion_count += 1
        elif alert_type in ("line_crossing", "LINE_CROSSING"):
            self.line_crossing_count += 1

    def record_typed_event(self, event_type: str) -> None:
        self.event_counts[event_type] = self.event_counts.get(event_type, 0) + 1

    def record_suppressed(self) -> None:
        self.suppressed_count += 1

    def record_ocr(self, attempts: int, valid: int) -> None:
        self.ocr_attempts = attempts
        self.ocr_valid = valid

    @property
    def fps(self) -> float:
        if len(self._frame_times) < 2:
            return 0.0
        elapsed = self._frame_times[-1] - self._frame_times[0]
        if elapsed <= 0:
            return 0.0
        return round((len(self._frame_times) - 1) / elapsed, 1)

    @property
    def avg_latency_ms(self) -> float:
        if not self._latencies:
            return 0.0
        return round(sum(self._latencies) / len(self._latencies), 2)

    @property
    def p50_latency_ms(self) -> float:
        if not self._latencies:
            return 0.0
        ordered = sorted(self._latencies)
        return round(ordered[len(ordered) // 2], 2)

    def snapshot(self) -> dict:
        uptime = round(time.time() - self.started_at, 1)
        return {
            "fps": self.fps,
            "total_frames": self.total_frames,
            "intrusion_alerts": self.intrusion_count,
            "line_crossing_alerts": self.line_crossing_count,
            "total_alerts": self.intrusion_count + self.line_crossing_count,
            "event_counts": dict(self.event_counts),
            "suppressed_events": self.suppressed_count,
            "avg_latency_ms": self.avg_latency_ms,
            "p50_latency_ms": self.p50_latency_ms,
            "ocr_attempts": self.ocr_attempts,
            "ocr_valid": self.ocr_valid,
            "uptime_seconds": uptime,
        }
