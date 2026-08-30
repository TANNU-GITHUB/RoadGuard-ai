"""Camera-aware analytics pipeline: detect → track → temporal state → events."""
from __future__ import annotations

import time
from dataclasses import dataclass
from datetime import datetime, timezone
from typing import Any

import numpy as np

from . import config, db
from .alert import raise_alert
from .evidence import save_evidence
from .anpr.correlate import apply_anpr_to_track
from .anpr.pipeline import AnprPipeline
from .confidence import score_event
from .event_engine import (
    evaluate_intrusion,
    evaluate_line_crossing,
    evaluate_stationary,
    evaluate_stop_line,
    evaluate_wrong_way,
)
from .direction import PerspectiveCorrector
from .event_types import (
    INTRUSION,
    LEGACY_TYPES,
    LINE_CROSSING,
    PIPELINE_CONFIRMED,
    PIPELINE_SUPPRESSED,
    CandidateEvent,
)
from .suppression import DUPLICATE_EVENT, INSUFFICIENT_DWELL, TRACK_TOO_SHORT, suppress
from .track_state import TrackState, TrackStore
from .zone_utils import CountingLine, RestrictedZone


@dataclass
class ParsedDetection:
    track_id: int
    class_id: int
    class_name: str
    x: float
    y: float
    bbox: tuple[float, float, float, float]
    confidence: float


def parse_yolo_result(result) -> list[ParsedDetection]:
    detections: list[ParsedDetection] = []
    boxes = getattr(result, "boxes", None)
    if boxes is None or boxes.id is None:
        return detections
    xyxy = boxes.xyxy.cpu().numpy()
    xywh = boxes.xywh.cpu().numpy()
    ids = boxes.id.cpu().numpy()
    cls = boxes.cls.cpu().numpy()
    confs = boxes.conf.cpu().numpy()
    names = getattr(result, "names", None) or config.CLASS_NAMES
    for (x1, y1, x2, y2), (x, y, w, h), tid, cid, conf in zip(xyxy, xywh, ids, cls, confs):
        class_id = int(cid)
        class_name = names.get(class_id, config.CLASS_NAMES.get(class_id, str(class_id))) if isinstance(names, dict) else str(class_id)
        detections.append(
            ParsedDetection(
                track_id=int(tid),
                class_id=class_id,
                class_name=class_name,
                x=float(x),
                y=float(y + h / 2),
                bbox=(float(x1), float(y1), float(x2), float(y2)),
                confidence=float(conf),
            )
        )
    return detections


class AnalyticsPipeline:
    def __init__(
        self,
        camera_id: str | None = None,
        anpr: AnprPipeline | None = None,
        metrics=None,
    ):
        self.camera_id = camera_id or config.CAMERA_ID
        self.store = TrackStore()
        self.metrics = metrics
        self.anpr = anpr or AnprPipeline()
        self.frame_index = 0
        self.last_latency_ms = 0.0
        self._rebuild_geometry()

    def _rebuild_geometry(self) -> None:
        self.zone = RestrictedZone("Restricted Area", config.RESTRICTED_ZONE_POINTS)
        self.line = CountingLine("Entry Line", *config.COUNTING_LINE)
        self.stop_line = CountingLine("Stop Line", *config.STOP_LINE)
        # Build perspective corrector if calibration points are configured
        if config.PERSPECTIVE_POINTS_SRC and config.PERSPECTIVE_POINTS_DST:
            self.corrector = PerspectiveCorrector(
                src_points=config.PERSPECTIVE_POINTS_SRC,
                dst_points=config.PERSPECTIVE_POINTS_DST,
            )
        else:
            self.corrector = PerspectiveCorrector()  # identity / no-op

    def reset(self) -> None:
        self.store.clear()
        self.frame_index = 0
        self._rebuild_geometry()

    def process_detections(
        self,
        frame: np.ndarray | None,
        detections: list[ParsedDetection],
        now: float | None = None,
        camera_id: str | None = None,
    ) -> list[dict[str, Any]]:
        t0 = time.perf_counter()
        now = time.time() if now is None else now
        cam = camera_id or self.camera_id
        self.frame_index += 1
        emitted: list[dict[str, Any]] = []

        for det in detections:
            prev_pt = None
            existing = self.store.get(det.track_id)
            if existing and existing.history:
                prev_pt = existing.centroid
            track = self.store.update(
                track_id=det.track_id,
                camera_id=cam,
                class_id=det.class_id,
                class_name=det.class_name,
                x=det.x,
                y=det.y,
                bbox=det.bbox,
                confidence=det.confidence,
                now=now,
            )
            curr = (det.x, det.y)

            if det.class_id in config.VEHICLE_CLASS_IDS:
                db.upsert_observation(
                    {
                        "camera_id": cam,
                        "track_id": track.track_id,
                        "vehicle_class": track.class_name,
                        "plate": track.plate_normalized,
                        "plate_raw": track.plate_raw,
                        "plate_confidence": track.plate_confidence,
                        "plate_valid": track.plate_valid,
                        "validation_status": track.plate_validation_status,
                        "first_seen": datetime.fromtimestamp(track.first_seen, tz=timezone.utc).isoformat(),
                        "last_seen": datetime.fromtimestamp(now, tz=timezone.utc).isoformat(),
                    }
                )

            if (
                config.ANPR_ENABLED
                and frame is not None
                and det.class_id in config.VEHICLE_CLASS_IDS
                and self.frame_index % max(1, config.ANPR_INTERVAL_FRAMES) == 0
            ):
                if track.plate_valid is not True:
                    crop = _crop(frame, det.bbox)
                    apply_anpr_to_track(track, self.anpr.run(crop))

            candidates = [
                evaluate_intrusion(track, self.zone, now),
                evaluate_line_crossing(track, self.line, prev_pt, curr, now),
                evaluate_wrong_way(track, now, corrector=self.corrector),
                evaluate_stationary(track, now),
                evaluate_stop_line(track, self.stop_line, prev_pt, curr, config.TRAFFIC_SIGNAL, now),
            ]
            for cand in candidates:
                if cand is None:
                    continue
                score_event(cand, track)
                require_dwell = cand.event_type == INTRUSION
                suppress(cand, track, now, require_dwell=require_dwell)
                record = self._persist(cand, track, frame)
                if record:
                    emitted.append(record)

        self.store.prune(now)
        self.last_latency_ms = (time.perf_counter() - t0) * 1000.0
        return emitted

    def _persist(self, event: CandidateEvent, track: TrackState, frame: np.ndarray | None) -> dict[str, Any] | None:
        noisy = {DUPLICATE_EVENT, TRACK_TOO_SHORT, INSUFFICIENT_DWELL}
        if event.pipeline_status == PIPELINE_SUPPRESSED and event.suppression_reason in noisy:
            if self.metrics is not None:
                self.metrics.record_suppressed()
            return None
        ts = datetime.fromtimestamp(event.timestamp, tz=timezone.utc).isoformat()
        payload = {
            "event_type": event.event_type,
            "camera_id": event.camera_id,
            "track_id": event.track_id,
            "timestamp": ts,
            "vehicle_class": event.vehicle_class,
            "plate": event.plate,
            "plate_raw": event.plate_raw,
            "confidence": event.confidence,
            "pipeline_status": event.pipeline_status,
            "review_status": "UNREVIEWED",
            "suppression_reason": event.suppression_reason,
            "metadata": {
                **event.metadata,
                "trajectory": track.points()[-20:],
            },
            "component_scores": event.component_scores,
        }
        event_id = db.insert_event(payload)
        payload["id"] = event_id

        if event.pipeline_status == PIPELINE_CONFIRMED:
            if frame is not None:
                path = save_evidence(frame, event, track)
                db.attach_evidence(event_id, path)
                payload["evidence_path"] = path
            track.record_event(event.event_type, event.timestamp, {"id": event_id, "confidence": event.confidence})
            legacy = LEGACY_TYPES.get(event.event_type, event.event_type.lower())
            details = {
                "track_id": event.track_id,
                "camera_id": event.camera_id,
                "event_id": event_id,
                "confidence": event.confidence,
                "class": event.vehicle_class,
                "plate": event.plate,
                **event.metadata,
            }
            if event.event_type == INTRUSION:
                details.setdefault("zone", event.metadata.get("zone"))
            if event.event_type == LINE_CROSSING:
                details.setdefault("line", event.metadata.get("line"))
            raise_alert(legacy, details, metrics=self.metrics)
            if self.metrics is not None:
                self.metrics.record_typed_event(event.event_type)
        elif event.pipeline_status == PIPELINE_SUPPRESSED and self.metrics is not None:
            self.metrics.record_suppressed()
        return payload


def _crop(frame: np.ndarray, bbox: tuple[float, float, float, float]) -> np.ndarray:
    h, w = frame.shape[:2]
    x1, y1, x2, y2 = [int(v) for v in bbox]
    x1, y1 = max(0, x1), max(0, y1)
    x2, y2 = min(w, x2), min(h, y2)
    if x2 <= x1 or y2 <= y1:
        return np.zeros((1, 1, 3), dtype=np.uint8)
    return frame[y1:y2, x1:x2]
