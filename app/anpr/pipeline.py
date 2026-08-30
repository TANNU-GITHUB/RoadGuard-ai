"""Modular ANPR: vehicle crop → plate detect → preprocess → OCR → normalize → validate."""
from __future__ import annotations

from dataclasses import dataclass
from typing import Optional

import numpy as np

from .. import config
from .detector import LowerBandPlateDetector, PlateDetector, YoloPlateDetector
from .ocr import OcrEngine, OcrResult, build_ocr_engine
from .preprocess import preprocess_plate
from .validator import ValidationResult, validate_plate


@dataclass
class AnprResult:
    raw_ocr: str
    normalized_plate: Optional[str]
    ocr_confidence: Optional[float]
    validation_status: str
    valid: Optional[bool]
    failed: bool
    reason: Optional[str]
    engine: str


class AnprPipeline:
    def __init__(
        self,
        plate_detector: PlateDetector | None = None,
        ocr_engine: OcrEngine | None = None,
        min_ocr_confidence: float | None = None,
    ):
        if plate_detector is not None:
            self.plate_detector = plate_detector
        elif config.PLATE_MODEL_WEIGHTS:
            try:
                self.plate_detector = YoloPlateDetector(config.PLATE_MODEL_WEIGHTS)
            except Exception:
                self.plate_detector = LowerBandPlateDetector()
        else:
            self.plate_detector = LowerBandPlateDetector()
        self.ocr = ocr_engine or build_ocr_engine(config.OCR_ENGINE)
        self.min_ocr_confidence = (
            min_ocr_confidence if min_ocr_confidence is not None else config.OCR_MIN_CONFIDENCE
        )
        self.stats = {
            "attempts": 0,
            "missing_plate": 0,
            "ocr_failed": 0,
            "low_confidence": 0,
            "valid": 0,
        }

    def run(self, vehicle_crop: np.ndarray) -> AnprResult:
        self.stats["attempts"] += 1
        plate_crop = self.plate_detector.detect(vehicle_crop)
        if plate_crop is None or getattr(plate_crop, "size", 0) == 0:
            self.stats["missing_plate"] += 1
            return AnprResult(
                raw_ocr="",
                normalized_plate=None,
                ocr_confidence=None,
                validation_status="MISSING_PLATE",
                valid=None,
                failed=True,
                reason="missing_or_occluded_plate",
                engine=getattr(self.ocr, "name", "unknown"),
            )
        prepared = preprocess_plate(plate_crop)
        ocr: OcrResult = self.ocr.read(prepared)
        if ocr.failed:
            self.stats["ocr_failed"] += 1
            return AnprResult(
                raw_ocr=ocr.raw_text,
                normalized_plate=None,
                ocr_confidence=ocr.confidence,
                validation_status="OCR_FAILED",
                valid=None,
                failed=True,
                reason=ocr.reason or "ocr_failure",
                engine=ocr.engine,
            )
        validation: ValidationResult = validate_plate(ocr.raw_text, ocr.confidence, self.min_ocr_confidence)
        if validation.status == "UNCONFIDENT":
            self.stats["low_confidence"] += 1
        if validation.valid:
            self.stats["valid"] += 1
        return AnprResult(
            raw_ocr=ocr.raw_text,
            normalized_plate=validation.normalized,
            ocr_confidence=ocr.confidence,
            validation_status=validation.status,
            valid=validation.valid,
            failed=False,
            reason=validation.notes,
            engine=ocr.engine,
        )
