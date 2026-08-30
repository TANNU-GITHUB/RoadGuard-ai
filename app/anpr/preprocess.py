"""Plate crop preprocessing."""
from __future__ import annotations

import cv2
import numpy as np


def preprocess_plate(crop: np.ndarray) -> np.ndarray:
    if crop is None or crop.size == 0:
        return crop
    gray = cv2.cvtColor(crop, cv2.COLOR_BGR2GRAY) if crop.ndim == 3 else crop
    h, w = gray.shape[:2]
    scale = 1.0
    if h < 32 or w < 80:
        scale = max(32 / max(h, 1), 80 / max(w, 1))
        gray = cv2.resize(gray, (max(1, int(w * scale)), max(1, int(h * scale))), interpolation=cv2.INTER_CUBIC)
    gray = cv2.bilateralFilter(gray, 7, 50, 50)
    clahe = cv2.createCLAHE(clipLimit=2.0, tileGridSize=(8, 8))
    gray = clahe.apply(gray)
    return gray
