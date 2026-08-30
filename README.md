# RoadGuard AI — Intelligent Video Analytics & Traffic Incident Detection Platform

Real-time video analytics platform featuring **temporal event detection**, **ANPR (Automatic Number Plate Recognition)**, and **traffic rule enforcement** powered by YOLOv8, ByteTrack, and a FastAPI backend with SQLite persistence.

## Problem Statement
Traffic monitoring systems often rely on single-frame triggers which generate a high rate of false positives. RoadGuard AI solves this by introducing a **Temporal Event Engine** that builds persistent state for every vehicle, requiring trajectory consistency, dwell time, and event cooldowns before confirming a violation. 

## Features
- **Temporal Event Engine**: Tracks history, movement direction, velocity, and dwell time.
- **Wrong-Way Detection**: Trajectory-based wrong-way detection using temporal consistency.
- **Stationary Vehicle Detection**: Tracks displacement over time to find stopped vehicles.
- **Stop-Line Violation**: Detects crossings when the traffic signal is RED.
- **ANPR Pipeline**: Modular OCR integration with plate validation and normalization.
- **Vehicle/Event Correlation**: Associates plates with tracked vehicles and their corresponding events.
- **False-Positive Suppression**: Dedicated suppression layer based on track age, tracking stability, event cooldown, and dwell time.
- **Evidence Generation**: Saves annotated image crops for confirmed events.
- **Persistent Database**: SQLite storage for events, observations, and metrics.
- **Dashboard API**: Rich FastAPI endpoints for querying events, health, and reviewing alerts.
- **Camera Health Monitoring**: Detects frozen, offline, or degraded camera streams.
- **Inference Optimization**: ONNX support for high FPS on CPU/Edge hardware.

## Architecture
RoadGuard AI strictly separates layers to keep business logic testable:
1. Video Ingestion (OpenCV)
2. Detection (YOLO) & Tracking (ByteTrack)
3. Temporal State & ANPR Branch (OCR)
4. Event Engine (Rules)
5. Confidence/Suppression (False-positive filtering)
6. Evidence & DB Persistence (SQLite)
7. FastAPI Backend
8. Live Dashboard UI

## CV Pipeline & Temporal Event Engine
- **Tracking**: Maintains vehicle history (trajectory, dwell time, zone state).
- **Events**: Events are generated not from a single frame, but from state transitions over time.
- **Confidence Scoring**: Explainable heuristic score based on detection confidence, tracking stability, temporal consistency, rule confidence, and OCR confidence.

## Database & API
- **SQLite**: Stores `VehicleObservation`, `Event`, `Evidence`, and `Metrics`.
- **API**: `/events`, `/cameras`, `/metrics`, `/health` built with FastAPI.
- **Event Review**: Dashboard users can mark events as `CONFIRMED`, `REJECTED`, or `REVIEW_REQUIRED`.

## Deployment & Edge Architecture
- **Multi-Camera Readiness**: Every event is tagged with `camera_id`.
- **Docker**: Containerized application ready for edge deployment.
- **ONNX Optimization**: Optimized inference path for CPU/Edge devices without requiring NVIDIA GPUs.

## Testing
- Pytest test suite covering all geometry, state machine logic, and API endpoints. 
- API/DB integration tests.
- Run via: `pytest tests/ -v`

## Evaluation Methodology
Evaluation tools are provided via `scripts/evaluate.py`. You must provide your own ground-truth labeled JSON files to compute detection, ANPR, and event metrics (Precision, Recall, F1, False-Positive Rate).

*Note: As per requirements, we do not invent or hardcode model accuracy, FPS, or dataset results without executing benchmarks.*

## Limitations (Resolved)
- ~~OCR Engine is currently a stub~~ → **PaddleOCR** is now integrated as the default production OCR engine. EasyOCR and Tesseract remain available as alternatives. Set `OCR_ENGINE=paddleocr` (default), `easyocr`, `tesseract`, or `stub`.
- ~~Direction detection assumes a calibrated 2D plane~~ → An optional **perspective corrector** (homography-based) is now available. Supply 4 source/destination point pairs via `runtime_config.json` or environment variables to enable bird's-eye-view coordinate warping for accurate heading estimation under camera perspective distortion.

## Future Work
- Integration with external VMS (Video Management Systems).
- Distributed architecture (Redis/Kafka) for multi-node deployments.
- True 3D calibration for velocity estimation in km/h.

---
### Quick Start
```bash
python -m venv venv
venv\Scripts\activate  # Windows
pip install -r requirements.txt
uvicorn app.main:app --reload --port 8000
```

### Docker Setup
```bash
docker build -t roadguard-ai .
docker run -p 8000:8000 roadguard-ai
```
