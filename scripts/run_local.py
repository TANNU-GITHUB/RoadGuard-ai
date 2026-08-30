"""
CLI pipeline with an OpenCV window.

Usage:
    python scripts/run_local.py
    python scripts/run_local.py --source 0
    python scripts/run_local.py --source your_video.mp4
"""
import argparse
import sys
from pathlib import Path

import cv2
import numpy as np

sys.path.append(str(Path(__file__).resolve().parent.parent))

from app import config
from app.pipeline import AnalyticsPipeline, parse_yolo_result
from app.detector import ObjectDetector


def main(source):
    detector = ObjectDetector(
        model_path=config.MODEL_WEIGHTS,
        conf=config.CONFIDENCE_THRESHOLD,
        classes=config.DETECT_CLASSES,
        imgsz=config.IMGSZ,
    )
    pipeline = AnalyticsPipeline(camera_id=config.CAMERA_ID)

    cap = cv2.VideoCapture(source)
    if not cap.isOpened():
        raise SystemExit(f"Could not open video source: {source}")

    while True:
        ok, frame = cap.read()
        if not ok:
            cap.set(cv2.CAP_PROP_POS_FRAMES, 0)
            continue

        result = detector.track(frame)
        annotated = result.plot()

        pts = np.array(config.RESTRICTED_ZONE_POINTS, dtype=np.int32)
        cv2.polylines(annotated, [pts], True, (0, 0, 255), 2)
        cv2.line(annotated, config.COUNTING_LINE[0], config.COUNTING_LINE[1], (255, 120, 0), 2)
        cv2.line(annotated, config.STOP_LINE[0], config.STOP_LINE[1], (0, 200, 255), 2)

        detections = parse_yolo_result(result)
        pipeline.process_detections(frame, detections, camera_id=config.CAMERA_ID)

        cv2.imshow("RoadGuard AI - press q to quit", annotated)
        if cv2.waitKey(1) & 0xFF == ord("q"):
            break

    cap.release()
    cv2.destroyAllWindows()


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    default = config.DEFAULT_VIDEO
    parser.add_argument("--source", default=default, help="0 for webcam, or path/URL to a video")
    args = parser.parse_args()
    src = int(args.source) if args.source.isdigit() else args.source
    main(src)
