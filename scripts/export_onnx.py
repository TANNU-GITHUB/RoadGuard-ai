"""Export YOLOv8 weights to ONNX. Does not invent performance numbers."""
import argparse
import sys
from pathlib import Path

sys.path.append(str(Path(__file__).resolve().parent.parent))

from ultralytics import YOLO

from app import config


def main():
    parser = argparse.ArgumentParser(description="Export YOLO weights to ONNX")
    parser.add_argument("--weights", default=config.MODEL_WEIGHTS)
    parser.add_argument("--imgsz", type=int, default=config.IMGSZ, help="export image size, e.g. 320 or 640")
    args = parser.parse_args()
    model = YOLO(args.weights)
    out = model.export(format="onnx", imgsz=args.imgsz)
    print(f"Exported ONNX model to: {out}")
    print("To use it, set MODEL_WEIGHTS to the .onnx path (env or config).")


if __name__ == "__main__":
    main()
