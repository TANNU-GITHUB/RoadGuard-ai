"""Replaceable plate detectors."""
from __future__ import annotations

from typing import Optional, Protocol

import cv2
import numpy as np


class PlateDetector(Protocol):
    def detect(self, vehicle_crop: np.ndarray) -> Optional[np.ndarray]:
        ...


class LowerBandPlateDetector:
    """Heuristic: plate-like region in the lower third of a vehicle crop."""

    def detect(self, vehicle_crop: np.ndarray) -> Optional[np.ndarray]:
        if vehicle_crop is None or vehicle_crop.size == 0:
            return None
        h, w = vehicle_crop.shape[:2]
        if h < 12 or w < 20:
            return None
        band = vehicle_crop[int(h * 0.55) : h, int(w * 0.1) : int(w * 0.9)]
        if band.size == 0:
            return None
        gray = cv2.cvtColor(band, cv2.COLOR_BGR2GRAY)
        gray = cv2.bilateralFilter(gray, 5, 40, 40)
        edges = cv2.Canny(gray, 60, 160)
        contours, _ = cv2.findContours(edges, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
        best = None
        best_score = 0.0
        bh, bw = band.shape[:2]
        for cnt in contours:
            x, y, cw, ch = cv2.boundingRect(cnt)
            if ch < 8 or cw < 20:
                continue
            aspect = cw / max(ch, 1)
            if aspect < 1.8 or aspect > 7.5:
                continue
            area = cw * ch
            score = area * (1.0 if 2.5 <= aspect <= 5.5 else 0.6)
            if score > best_score:
                best_score = score
                best = band[y : y + ch, x : x + cw]
        if best is not None:
            return best
        return band


class YoloPlateDetector:
    """Optional YOLO plate detector when PLATE_MODEL_WEIGHTS is provided."""

    def __init__(self, weights: str, conf: float = 0.25):
        from ultralytics import YOLO

        self.model = YOLO(weights)
        self.conf = conf
        self._fallback = LowerBandPlateDetector()

    def detect(self, vehicle_crop: np.ndarray) -> Optional[np.ndarray]:
        if vehicle_crop is None or vehicle_crop.size == 0:
            return None
        try:
            result = self.model.predict(vehicle_crop, conf=self.conf, verbose=False)[0]
        except Exception:
            return self._fallback.detect(vehicle_crop)
        boxes = result.boxes
        if boxes is None or len(boxes) == 0:
            return self._fallback.detect(vehicle_crop)
        xyxy = boxes.xyxy.cpu().numpy()
        confs = boxes.conf.cpu().numpy()
        i = int(confs.argmax())
        x1, y1, x2, y2 = [int(v) for v in xyxy[i]]
        h, w = vehicle_crop.shape[:2]
        x1, y1 = max(0, x1), max(0, y1)
        x2, y2 = min(w, x2), min(h, y2)
        crop = vehicle_crop[y1:y2, x1:x2]
        return crop if crop.size else self._fallback.detect(vehicle_crop)
