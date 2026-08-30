"""Alert sink: optional JSONL debug log plus in-memory recent buffer."""
import json
import os
from collections import deque
from datetime import datetime, timezone
from pathlib import Path

from . import config

ALERTS_FILE = str(config.JSONL_PATH)
_recent: deque[dict] = deque(maxlen=500)


def raise_alert(alert_type: str, details: dict, metrics=None) -> dict:
    alert = {
        "timestamp": datetime.now(timezone.utc).isoformat(),
        "type": alert_type,
        **details,
    }
    print(f"[ALERT] {alert}")
    _recent.append(alert)
    if config.ALERTS_JSONL_ENABLED:
        with open(ALERTS_FILE, "a") as f:
            f.write(json.dumps(alert) + "\n")
    if metrics is not None:
        metrics.record_alert(alert_type)
    return alert


def get_recent_alerts(limit: int = 50):
    if _recent:
        return list(_recent)[-limit:]
    if not os.path.exists(ALERTS_FILE):
        return []
    with open(ALERTS_FILE) as f:
        lines = f.readlines()[-limit:]
    return [json.loads(line) for line in lines]


def clear_alerts() -> None:
    _recent.clear()
    Path(ALERTS_FILE).write_text("")
