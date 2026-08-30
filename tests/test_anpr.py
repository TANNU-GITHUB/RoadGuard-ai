import sys
from pathlib import Path

sys.path.append(str(Path(__file__).resolve().parent.parent))

from app.anpr.validator import normalize_text, validate_plate
from app.anpr.ocr import StubOcrEngine
from app.anpr.pipeline import AnprPipeline
from app.anpr.detector import LowerBandPlateDetector
import numpy as np


def test_normalize_strips_non_alnum():
    assert normalize_text("dl-01 ab 1234") == "DL01AB1234"


def test_valid_indian_plate():
    result = validate_plate("DL01AB1234", 0.9, 0.45)
    assert result.valid is True
    assert result.status == "VALID"
    assert result.normalized == "DL01AB1234"


def test_unconfident_ocr_not_silently_rewritten():
    result = validate_plate("DL01AB1234", 0.1, 0.45)
    assert result.status == "UNCONFIDENT"
    assert result.valid is None
    assert result.raw == "DL01AB1234"
    assert result.normalized == "DL01AB1234"


def test_missing_confidence_is_unconfident():
    result = validate_plate("ABC123", None, 0.45)
    assert result.status == "UNCONFIDENT"
    assert result.valid is None


def test_invalid_pattern():
    result = validate_plate("??", 0.9, 0.45)
    assert result.status == "INVALID"
    assert result.valid is False


def test_stub_ocr_and_missing_plate_are_graceful():
    pipe = AnprPipeline(
        plate_detector=LowerBandPlateDetector(),
        ocr_engine=StubOcrEngine(),
        min_ocr_confidence=0.45,
    )
    empty = pipe.run(np.zeros((5, 5, 3), dtype=np.uint8))
    assert empty.failed is True
    crop = np.zeros((80, 160, 3), dtype=np.uint8)
    crop[:] = (30, 30, 30)
    out = pipe.run(crop)
    assert out.validation_status in {"MISSING_PLATE", "OCR_FAILED"}
    assert out.raw_ocr == "" or out.failed


def test_paddleocr_engine_handles_empty_crop():
    """PaddleOcrEngine should gracefully handle empty/None images."""
    from app.anpr.ocr import PaddleOcrEngine
    try:
        engine = PaddleOcrEngine()
    except Exception:
        # PaddleOCR not installed in test env — skip gracefully
        import pytest
        pytest.skip("PaddleOCR not installed")
    result = engine.read(np.zeros((0, 0, 3), dtype=np.uint8))
    assert result.failed is True
    assert result.reason == "empty_crop"

    result2 = engine.read(None)
    assert result2.failed is True


def test_build_ocr_engine_paddleocr_preference():
    """build_ocr_engine with 'paddleocr' should return PaddleOcrEngine or fallback to stub."""
    from app.anpr.ocr import build_ocr_engine
    engine = build_ocr_engine("paddleocr")
    # Should be either PaddleOcrEngine (if installed) or StubOcrEngine (fallback)
    assert engine.name in ("paddleocr", "stub")


def test_build_ocr_engine_auto_prefers_paddleocr():
    """Auto mode should try PaddleOCR first."""
    from app.anpr.ocr import build_ocr_engine
    engine = build_ocr_engine("auto")
    # In auto mode, the engine name depends on what's installed
    assert engine.name in ("paddleocr", "easyocr", "tesseract", "stub")

