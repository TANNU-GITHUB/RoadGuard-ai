"""
Thin wrapper around Ultralytics YOLOv8 for detection + ByteTrack tracking.
Supports .pt and .onnx weights.
"""
from ultralytics import YOLO


class ObjectDetector:
    def __init__(
        self,
        model_path: str = "yolov8n.pt",
        conf: float = 0.4,
        classes=None,
        imgsz: int = 640,
    ):
        self.model = YOLO(model_path)
        self.conf = conf
        self.classes = classes
        self.imgsz = imgsz
        self.model_path = model_path

    def track(self, frame):
        results = self.model.track(
            frame,
            persist=True,
            conf=self.conf,
            classes=self.classes,
            imgsz=self.imgsz,
            tracker="bytetrack.yaml",
            verbose=False,
        )
        return results[0]
