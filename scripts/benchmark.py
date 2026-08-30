"""
Benchmark inference backends and image sizes. Prints measured values only.

Examples:
  python scripts/benchmark.py --source 8698-213454544.mp4 --frames 50
  python scripts/benchmark.py --weights yolov8n.pt --imgsz 320 640 --frames 30
"""
from __future__ import annotations

import argparse
import json
import os
import sys
import time
from pathlib import Path

import cv2
import numpy as np

sys.path.append(str(Path(__file__).resolve().parent.parent))

from app import config


def _rss_mb() -> float | None:
    try:
        import psutil

        return round(psutil.Process(os.getpid()).memory_info().rss / (1024 * 1024), 1)
    except Exception:
        return None


def _load_frames(source: str, count: int) -> list[np.ndarray]:
    cap = cv2.VideoCapture(source)
    if not cap.isOpened():
        raise SystemExit(f"Could not open source: {source}")
    frames = []
    while len(frames) < count:
        ok, frame = cap.read()
        if not ok:
            break
        frames.append(frame)
    cap.release()
    if not frames:
        raise SystemExit("No frames could be decoded from the source.")
    return frames


def _run(model, frames, imgsz: int) -> dict:
    # Warmup
    model.predict(frames[0], imgsz=imgsz, verbose=False)
    latencies = []
    mem0 = _rss_mb()
    t0 = time.perf_counter()
    for frame in frames:
        s = time.perf_counter()
        model.predict(frame, imgsz=imgsz, verbose=False)
        latencies.append((time.perf_counter() - s) * 1000.0)
    elapsed = time.perf_counter() - t0
    mem1 = _rss_mb()
    latencies.sort()
    return {
        "frames": len(frames),
        "elapsed_s": round(elapsed, 3),
        "fps": round(len(frames) / elapsed, 2) if elapsed > 0 else None,
        "avg_latency_ms": round(sum(latencies) / len(latencies), 2),
        "p50_latency_ms": round(latencies[len(latencies) // 2], 2),
        "rss_mb_before": mem0,
        "rss_mb_after": mem1,
    }


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--source", default=config.DEFAULT_VIDEO)
    parser.add_argument("--frames", type=int, default=40)
    parser.add_argument("--weights", nargs="*", default=None, help="weight files to compare, e.g. yolov8n.pt yolov8n.onnx")
    parser.add_argument("--imgsz", nargs="*", type=int, default=[320, 640])
    parser.add_argument("--out", help="optional JSON output path")
    args = parser.parse_args()

    from ultralytics import YOLO

    weights = args.weights or [config.MODEL_WEIGHTS]
    frames = _load_frames(args.source, args.frames)
    results = []
    for w in weights:
        path = Path(w)
        if not path.exists() and w == "yolov8n.pt":
            # Ultralytics may download this on first use; still a real run.
            pass
        elif not path.exists():
            results.append({"weights": w, "skipped": True, "reason": "file_not_found"})
            continue
        try:
            model = YOLO(w)
        except Exception as exc:
            results.append({"weights": w, "skipped": True, "reason": str(exc)})
            continue
        backend = "onnx" if str(w).endswith(".onnx") else "pytorch"
        for imgsz in args.imgsz:
            print(f"Running {w} imgsz={imgsz} ({backend}) on {len(frames)} frames...")
            metrics = _run(model, frames, imgsz)
            metrics.update({"weights": w, "backend": backend, "imgsz": imgsz, "skipped": False})
            results.append(metrics)
            print(json.dumps(metrics, indent=2))

    report = {
        "source": args.source,
        "note": "Measured on this machine for this run. Not a published accuracy claim.",
        "results": results,
    }
    print(json.dumps(report, indent=2))
    if args.out:
        Path(args.out).write_text(json.dumps(report, indent=2))


if __name__ == "__main__":
    main()
