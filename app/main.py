"""
RoadGuard AI FastAPI service.
Preserves original endpoints and adds events, analytics, cameras, and review APIs.
"""
from __future__ import annotations

import threading
import time
from pathlib import Path
import shutil

import cv2
import numpy as np
from fastapi import FastAPI, HTTPException, Query, UploadFile, File
from fastapi.responses import FileResponse, HTMLResponse, Response, StreamingResponse
from fastapi.staticfiles import StaticFiles

from . import config, db
from .alert import clear_alerts, get_recent_alerts
from .camera_health import CameraHealthMonitor
from .metrics import RuntimeMetrics
from .pipeline import AnalyticsPipeline, parse_yolo_result
from .schemas import AnalysisStart, ConfigUpdate, EventReview, VideoRegister

app = FastAPI(
    title="RoadGuard AI",
    description="Intelligent video analytics and traffic incident detection",
    version="2.0.0",
)
app.mount("/static", StaticFiles(directory="static"), name="static")

Path(config.EVIDENCE_DIR).mkdir(parents=True, exist_ok=True)
app.mount("/evidence", StaticFiles(directory=config.EVIDENCE_DIR), name="evidence")

metrics = RuntimeMetrics()
pipeline = AnalyticsPipeline(camera_id=config.CAMERA_ID, metrics=metrics)
health_monitors: dict[str, CameraHealthMonitor] = {
    config.CAMERA_ID: CameraHealthMonitor(config.CAMERA_ID)
}

_stream_lock = threading.Lock()
_restart_stream = threading.Event()
_analysis_enabled = threading.Event()
_analysis_enabled.set()
_detector = None
_registered_videos: dict[str, VideoRegister] = {}


def get_detector():
    global _detector
    if _detector is None:
        from .detector import ObjectDetector

        _detector = ObjectDetector(
            model_path=config.MODEL_WEIGHTS,
            conf=config.CONFIDENCE_THRESHOLD,
            classes=config.DETECT_CLASSES,
            imgsz=config.IMGSZ,
        )
    return _detector


def _safe_source(source: str) -> str:
    raw = source.strip()
    if raw.isdigit() or raw.startswith(("rtsp://", "http://", "https://")):
        return raw
    path = Path(raw)
    path = path.resolve() if path.is_absolute() else (config.PROJECT_ROOT / path).resolve()
    root = config.PROJECT_ROOT.resolve()
    try:
        path.relative_to(root)
    except ValueError as exc:
        raise HTTPException(
            400,
            "video_source must be a webcam index, URL, or a file under the project directory",
        ) from exc
    if not path.exists():
        raise HTTPException(400, f"video file not found: {path}")
    return str(path)


def _frame_sig(frame: np.ndarray) -> int:
    small = cv2.resize(frame, (24, 24))
    return hash(small.tobytes())


def process_frame(frame: np.ndarray, camera_id: str | None = None) -> np.ndarray:
    cam = camera_id or config.CAMERA_ID
    detector = get_detector()
    result = detector.track(frame)
    annotated = result.plot()

    pts = np.array(config.RESTRICTED_ZONE_POINTS, dtype=np.int32)
    cv2.polylines(annotated, [pts], isClosed=True, color=(0, 0, 255), thickness=3)
    cv2.line(annotated, config.COUNTING_LINE[0], config.COUNTING_LINE[1], (255, 120, 0), 3)
    cv2.line(annotated, config.STOP_LINE[0], config.STOP_LINE[1], (0, 200, 255), 2)
    cv2.putText(annotated, "RoadGuard AI", (20, 40), cv2.FONT_HERSHEY_SIMPLEX, 1.0, (0, 255, 0), 2)
    cv2.putText(
        annotated,
        f"{cam}  signal={config.TRAFFIC_SIGNAL}",
        (20, 72),
        cv2.FONT_HERSHEY_SIMPLEX,
        0.6,
        (200, 200, 200),
        2,
    )

    detections = parse_yolo_result(result)
    pipeline.process_detections(frame, detections, camera_id=cam)
    metrics.record_frame(pipeline.last_latency_ms)
    metrics.record_ocr(pipeline.anpr.stats["attempts"], pipeline.anpr.stats["valid"])
    monitor = health_monitors.setdefault(cam, CameraHealthMonitor(cam))
    monitor.mark_frame(_frame_sig(frame), metrics.fps)
    if metrics.total_frames % 30 == 0:
        db.insert_metrics_snapshot(
            {
                "fps": metrics.fps,
                "latency_ms": metrics.avg_latency_ms,
                "event_counts": metrics.event_counts,
                "ocr_stats": {"attempts": metrics.ocr_attempts, "valid": metrics.ocr_valid},
                "camera_health": monitor.snapshot(),
            }
        )
    return annotated


def _open_capture():
    """Try to open the video source. Returns the capture or None on failure."""
    source = config.VIDEO_SOURCE
    if isinstance(source, str) and source.isdigit():
        source = int(source)
    cap = cv2.VideoCapture(source)
    if not cap.isOpened():
        health_monitors.setdefault(config.CAMERA_ID, CameraHealthMonitor(config.CAMERA_ID)).mark_source_unavailable()
        cap.release()
        return None
    health_monitors.setdefault(config.CAMERA_ID, CameraHealthMonitor(config.CAMERA_ID)).mark_opened()
    return cap


def _make_placeholder_frame(width: int = 960, height: int = 540) -> np.ndarray:
    """Generate a dark placeholder frame with instructions."""
    frame = np.zeros((height, width, 3), dtype=np.uint8)
    # Dark gradient background
    for y in range(height):
        shade = int(20 + 15 * (y / height))
        frame[y, :] = (shade, shade + 5, shade + 2)

    # Title
    cv2.putText(frame, "RoadGuard AI", (width // 2 - 200, height // 2 - 80),
                cv2.FONT_HERSHEY_SIMPLEX, 1.5, (0, 200, 100), 3)
    # Instructions
    cv2.putText(frame, "No video source available", (width // 2 - 220, height // 2 - 20),
                cv2.FONT_HERSHEY_SIMPLEX, 0.9, (180, 180, 180), 2)
    cv2.putText(frame, "Go to Settings tab -> Upload a video file", (width // 2 - 280, height // 2 + 30),
                cv2.FONT_HERSHEY_SIMPLEX, 0.8, (100, 180, 255), 2)
    cv2.putText(frame, "The stream will start automatically", (width // 2 - 250, height // 2 + 70),
                cv2.FONT_HERSHEY_SIMPLEX, 0.7, (120, 120, 120), 1)
    # Pulsing dot to show the stream is alive
    dot_brightness = int(128 + 127 * (time.time() % 2 > 1))
    cv2.circle(frame, (width // 2 - 240, height // 2 - 85), 8, (0, dot_brightness, 0), -1)
    return frame


def gen_frames():
    cap = None
    monitor = health_monitors.setdefault(config.CAMERA_ID, CameraHealthMonitor(config.CAMERA_ID))
    try:
        cap = _open_capture()
        last_read = time.time()
        while True:
            # Handle stream restart requests
            if _restart_stream.is_set():
                _restart_stream.clear()
                pipeline.reset()
                if cap is not None:
                    cap.release()
                    cap = None
                try:
                    cap = _open_capture()
                except Exception:
                    cap = None

            if not _analysis_enabled.is_set():
                time.sleep(0.2)
                continue

            # If no capture is available, show placeholder and retry
            if cap is None or not cap.isOpened():
                if cap is not None:
                    cap.release()
                    cap = None
                placeholder = _make_placeholder_frame()
                ok, buffer = cv2.imencode(".jpg", placeholder, [cv2.IMWRITE_JPEG_QUALITY, 80])
                if ok:
                    yield (
                        b"--frame\r\n"
                        b"Content-Type: image/jpeg\r\n\r\n" + buffer.tobytes() + b"\r\n"
                    )
                time.sleep(2)  # Retry opening every 2 seconds
                cap = _open_capture()
                continue

            ok, frame = cap.read()
            now = time.time()
            if now - last_read > config.FRAME_TIMEOUT_SECONDS:
                monitor.mark_timeout()
            if not ok:
                pos = cap.get(cv2.CAP_PROP_POS_FRAMES)
                if pos and pos > 0:
                    cap.set(cv2.CAP_PROP_POS_FRAMES, 0)
                    continue
                monitor.mark_decode_failure()
                time.sleep(0.2)
                continue
            last_read = now

            try:
                with _stream_lock:
                    annotated = process_frame(frame, camera_id=config.CAMERA_ID)
            except Exception as exc:
                # If detection fails (e.g., model loading), still show the raw frame
                annotated = frame.copy()
                cv2.putText(annotated, f"Detection error: {exc}", (20, 40),
                            cv2.FONT_HERSHEY_SIMPLEX, 0.7, (0, 0, 255), 2)

            ok, buffer = cv2.imencode(".jpg", annotated, [cv2.IMWRITE_JPEG_QUALITY, 80])
            if not ok:
                monitor.mark_decode_failure()
                continue
            yield (
                b"--frame\r\n"
                b"Content-Type: image/jpeg\r\n\r\n" + buffer.tobytes() + b"\r\n"
            )
    finally:
        if cap is not None:
            cap.release()


@app.get("/")
def dashboard():
    with open("static/index.html") as f:
        return HTMLResponse(f.read())


@app.get("/video_feed")
def video_feed():
    return StreamingResponse(
        gen_frames(), media_type="multipart/x-mixed-replace; boundary=frame"
    )


@app.get("/alerts")
def alerts():
    return get_recent_alerts()


@app.get("/health")
def health():
    cam = health_monitors.get(config.CAMERA_ID)
    return {
        "status": "ok",
        "service": "RoadGuard-AI",
        "time": time.time(),
        "video_source": str(config.VIDEO_SOURCE),
        "model": config.MODEL_WEIGHTS,
        "camera_id": config.CAMERA_ID,
        "camera_health": cam.snapshot() if cam else {"status": "OFFLINE"},
    }


@app.get("/metrics")
def get_metrics():
    snap = metrics.snapshot()
    snap["camera_health"] = {
        cid: mon.snapshot() for cid, mon in health_monitors.items()
    }
    return snap


@app.get("/api/config")
def get_config():
    return config.as_dict()


@app.post("/api/config")
def update_config(payload: ConfigUpdate):
    data = {}
    if payload.restricted_zone_points is not None:
        if len(payload.restricted_zone_points) < 3:
            raise HTTPException(400, "Zone polygon needs at least 3 points")
        data["restricted_zone_points"] = payload.restricted_zone_points
    if payload.counting_line is not None:
        if len(payload.counting_line) != 2:
            raise HTTPException(400, "Counting line needs exactly 2 points")
        data["counting_line"] = payload.counting_line
    if payload.stop_line is not None:
        if len(payload.stop_line) != 2:
            raise HTTPException(400, "Stop line needs exactly 2 points")
        data["stop_line"] = payload.stop_line
    if payload.confidence_threshold is not None:
        data["confidence_threshold"] = payload.confidence_threshold
    if payload.video_source is not None:
        data["video_source"] = _safe_source(payload.video_source)
    if payload.traffic_signal is not None:
        sig = payload.traffic_signal.upper()
        if sig not in {"RED", "GREEN", "AMBER", "UNKNOWN"}:
            raise HTTPException(400, "traffic_signal must be RED, GREEN, AMBER, or UNKNOWN")
        data["traffic_signal"] = sig
    if payload.expected_direction is not None:
        data["expected_direction"] = payload.expected_direction
    if payload.expected_direction_deg is not None:
        data["expected_direction_deg"] = payload.expected_direction_deg
    if payload.camera_id is not None:
        data["camera_id"] = payload.camera_id
    if payload.wrong_way_enabled is not None:
        data["wrong_way_enabled"] = payload.wrong_way_enabled
    if payload.anpr_enabled is not None:
        data["anpr_enabled"] = payload.anpr_enabled

    if not data:
        raise HTTPException(400, "No configuration fields provided")

    config._apply_overrides(data)
    config.save_runtime_overrides()
    if _detector is not None:
        _detector.conf = config.CONFIDENCE_THRESHOLD
    pipeline.camera_id = config.CAMERA_ID
    pipeline.reset()
    db.upsert_camera(
        {
            "id": config.CAMERA_ID,
            "name": config.CAMERA_NAME,
            "source": str(config.VIDEO_SOURCE),
            "location": config.CAMERA_LOCATION,
            "expected_direction": config.EXPECTED_DIRECTION,
            "expected_direction_deg": config.EXPECTED_DIRECTION_DEG,
            "enabled": True,
        }
    )
    _restart_stream.set()
    return {"status": "updated", "config": config.as_dict()}


@app.post("/api/alerts/clear")
def reset_alerts():
    clear_alerts()
    db.clear_events()
    metrics.intrusion_count = 0
    metrics.line_crossing_count = 0
    metrics.event_counts.clear()
    metrics.suppressed_count = 0
    return {"status": "cleared"}


@app.get("/api/sample-frame")
def sample_frame():
    path = config.PROJECT_ROOT / "static" / "sample_frame.jpg"
    if not path.exists():
        cap = _open_capture()
        if cap is None:
            # No video source — return a placeholder frame
            placeholder = _make_placeholder_frame()
            ok, buffer = cv2.imencode(".jpg", placeholder)
            if not ok:
                raise HTTPException(500, "Could not generate placeholder frame")
            return Response(content=buffer.tobytes(), media_type="image/jpeg")
        ok, frame = cap.read()
        cap.release()
        if not ok:
            raise HTTPException(500, "Could not read a frame from the video source")
        cv2.imwrite(str(path), frame)
    with open(path, "rb") as f:
        return Response(content=f.read(), media_type="image/jpeg")


@app.post("/videos")
def register_video(payload: VideoRegister):
    source = _safe_source(payload.source) if not payload.source.isdigit() and "://" not in payload.source else payload.source
    rec = payload.model_copy(update={"source": source})
    _registered_videos[rec.camera_id] = rec
    camera = db.upsert_camera(
        {
            "id": rec.camera_id,
            "name": rec.name or rec.camera_id,
            "source": source,
            "location": rec.location,
            "expected_direction": rec.expected_direction,
            "expected_direction_deg": rec.expected_direction_deg,
            "enabled": rec.enabled,
        }
    )
    return {"status": "registered", "camera": camera}


@app.post("/analysis/start")
def start_analysis(payload: AnalysisStart):
    camera_id = payload.camera_id or config.CAMERA_ID
    source = payload.source
    if source is None and camera_id in _registered_videos:
        source = _registered_videos[camera_id].source
    if source is None:
        cam = db.get_camera(camera_id)
        source = cam["source"] if cam else str(config.VIDEO_SOURCE)
    if source and not str(source).isdigit() and "://" not in str(source):
        source = _safe_source(str(source))
    config._apply_overrides({"camera_id": camera_id, "video_source": source})
    config.save_runtime_overrides()
    pipeline.camera_id = camera_id
    pipeline.reset()
    health_monitors.setdefault(camera_id, CameraHealthMonitor(camera_id))
    _analysis_enabled.set()
    _restart_stream.set()
    return {"status": "started", "camera_id": camera_id, "source": source}


@app.post("/api/upload_video")
def upload_video(file: UploadFile = File(...)):
    upload_dir = Path(config.PROJECT_ROOT) / "data" / "uploads"
    upload_dir.mkdir(parents=True, exist_ok=True)
    
    # Save the file temporarily
    file_path = upload_dir / file.filename
    with open(file_path, "wb") as buffer:
        shutil.copyfileobj(file.file, buffer)
    
    # Set the video source to the uploaded file and restart the stream
    source_path = str(file_path)
    config._apply_overrides({"video_source": source_path})
    config.save_runtime_overrides()
    
    pipeline.reset()
    health_monitors.setdefault(config.CAMERA_ID, CameraHealthMonitor(config.CAMERA_ID))
    _analysis_enabled.set()
    _restart_stream.set()
    
    return {"status": "uploaded", "source": source_path}


@app.get("/events")
def list_events(
    event_type: str | None = None,
    camera_id: str | None = None,
    review_status: str | None = None,
    pipeline_status: str | None = None,
    min_confidence: float | None = Query(default=None, ge=0.0, le=1.0),
    since: str | None = None,
    until: str | None = None,
    limit: int = Query(default=100, ge=1, le=500),
    offset: int = Query(default=0, ge=0),
):
    return db.list_events(
        event_type=event_type,
        camera_id=camera_id,
        review_status=review_status,
        pipeline_status=pipeline_status,
        min_confidence=min_confidence,
        since=since,
        until=until,
        limit=limit,
        offset=offset,
    )


@app.get("/events/{event_id}")
def get_event(event_id: int):
    event = db.get_event(event_id)
    if not event:
        raise HTTPException(404, "event not found")
    return event


@app.patch("/events/{event_id}/review")
def patch_event_review(event_id: int, payload: EventReview):
    if not db.get_event(event_id):
        raise HTTPException(404, "event not found")
    try:
        updated = db.review_event(event_id, payload.review_status, payload.reason)
    except ValueError as exc:
        raise HTTPException(400, str(exc)) from exc
    return updated


@app.get("/analytics/summary")
def analytics_summary():
    summary = db.analytics_summary()
    runtime = metrics.snapshot()
    summary["fps"] = runtime["fps"]
    summary["avg_latency_ms"] = runtime["avg_latency_ms"]
    summary["p50_latency_ms"] = runtime["p50_latency_ms"]
    return summary


@app.get("/analytics/timeline")
def analytics_timeline(limit: int = Query(default=200, ge=1, le=1000)):
    return db.analytics_timeline(limit=limit)


@app.get("/cameras")
def cameras():
    return db.list_cameras()


@app.get("/cameras/{camera_id}")
def get_camera(camera_id: str):
    cam = db.get_camera(camera_id)
    if not cam:
        raise HTTPException(404, "camera not found")
    return cam


@app.get("/cameras/{camera_id}/health")
def camera_health(camera_id: str):
    if db.get_camera(camera_id) is None and camera_id not in health_monitors:
        raise HTTPException(404, "camera not found")
    mon = health_monitors.get(camera_id)
    if mon is None:
        return {"camera_id": camera_id, "status": "OFFLINE", "reasons": ["no_active_stream"]}
    return mon.snapshot()


@app.get("/api/evidence/{event_id}")
def get_evidence_file(event_id: int):
    event = db.get_event(event_id)
    if not event or not event.get("evidence_path"):
        raise HTTPException(404, "evidence not found")
    path = Path(event["evidence_path"]).resolve()
    evidence_root = Path(config.EVIDENCE_DIR).resolve()
    try:
        path.relative_to(evidence_root)
    except ValueError as exc:
        raise HTTPException(400, "invalid evidence path") from exc
    if not path.exists():
        raise HTTPException(404, "evidence file missing")
    return FileResponse(path, media_type="image/jpeg")
