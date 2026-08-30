"""Replaceable OCR engines. Uncertain output is never silently rewritten."""
from __future__ import annotations

from dataclasses import dataclass
from typing import Optional, Protocol

import numpy as np


@dataclass
class OcrResult:
    raw_text: str
    confidence: Optional[float]
    engine: str
    failed: bool = False
    reason: Optional[str] = None


class OcrEngine(Protocol):
    name: str

    def read(self, image: np.ndarray) -> OcrResult:
        ...


class StubOcrEngine:
    """Always returns a failed read so the pipeline stays GPU/OCR optional."""

    name = "stub"

    def read(self, image: np.ndarray) -> OcrResult:
        if image is None or getattr(image, "size", 0) == 0:
            return OcrResult("", None, self.name, failed=True, reason="empty_crop")
        return OcrResult("", None, self.name, failed=True, reason="ocr_engine_unavailable")


class EasyOcrEngine:
    name = "easyocr"

    def __init__(self):
        import easyocr

        self._reader = easyocr.Reader(["en"], gpu=False)

    def read(self, image: np.ndarray) -> OcrResult:
        if image is None or getattr(image, "size", 0) == 0:
            return OcrResult("", None, self.name, failed=True, reason="empty_crop")
        try:
            results = self._reader.readtext(image)
        except Exception as exc:
            return OcrResult("", None, self.name, failed=True, reason=f"ocr_exception:{exc}")
        if not results:
            return OcrResult("", None, self.name, failed=True, reason="no_text")
        text, conf = max(((r[1], float(r[2])) for r in results), key=lambda t: t[1])
        return OcrResult(raw_text=text, confidence=conf, engine=self.name, failed=False)


class TesseractOcrEngine:
    name = "tesseract"

    def read(self, image: np.ndarray) -> OcrResult:
        if image is None or getattr(image, "size", 0) == 0:
            return OcrResult("", None, self.name, failed=True, reason="empty_crop")
        try:
            import pytesseract
            from pytesseract import Output
        except ImportError:
            return OcrResult("", None, self.name, failed=True, reason="pytesseract_not_installed")
        try:
            data = pytesseract.image_to_data(image, output_type=Output.DICT, config="--psm 7")
        except Exception as exc:
            return OcrResult("", None, self.name, failed=True, reason=f"ocr_exception:{exc}")
        texts = []
        confs = []
        for txt, conf in zip(data.get("text", []), data.get("conf", [])):
            try:
                c = float(conf)
            except (TypeError, ValueError):
                continue
            if txt and txt.strip() and c >= 0:
                texts.append(txt.strip())
                confs.append(c / 100.0)
        if not texts:
            return OcrResult("", None, self.name, failed=True, reason="no_text")
        raw = "".join(texts)
        mean_c = sum(confs) / len(confs)
        return OcrResult(raw_text=raw, confidence=mean_c, engine=self.name, failed=False)



class PaddleOcrEngine:
    """Production OCR engine using PaddleOCR — good accuracy on license plates, CPU-friendly."""

    name = "paddleocr"

    def __init__(self):
        from paddleocr import PaddleOCR

        self._ocr = PaddleOCR(use_angle_cls=True, lang="en", use_gpu=False, show_log=False)

    def read(self, image: np.ndarray) -> OcrResult:
        if image is None or getattr(image, "size", 0) == 0:
            return OcrResult("", None, self.name, failed=True, reason="empty_crop")
        try:
            results = self._ocr.ocr(image, cls=True)
        except Exception as exc:
            return OcrResult("", None, self.name, failed=True, reason=f"ocr_exception:{exc}")
        # PaddleOCR returns a list of pages; each page is a list of line results.
        # Each line result is [[box_coords], (text, confidence)].
        if not results or not results[0]:
            return OcrResult("", None, self.name, failed=True, reason="no_text")
        lines = results[0]
        best_text = ""
        best_conf = 0.0
        for line in lines:
            if not line or len(line) < 2:
                continue
            text_conf = line[1]
            if isinstance(text_conf, (list, tuple)) and len(text_conf) >= 2:
                txt, conf = str(text_conf[0]), float(text_conf[1])
            else:
                continue
            if conf > best_conf:
                best_conf = conf
                best_text = txt
        if not best_text:
            return OcrResult("", None, self.name, failed=True, reason="no_text")
        return OcrResult(raw_text=best_text, confidence=best_conf, engine=self.name, failed=False)


def build_ocr_engine(preference: str = "auto") -> OcrEngine:
    pref = (preference or "auto").lower()
    if pref == "stub":
        return StubOcrEngine()
    if pref == "paddleocr":
        try:
            return PaddleOcrEngine()
        except Exception:
            return StubOcrEngine()
    if pref == "easyocr":
        try:
            return EasyOcrEngine()
        except Exception:
            return StubOcrEngine()
    if pref == "tesseract":
        return TesseractOcrEngine()
    if pref == "auto":
        # Prefer PaddleOCR > EasyOCR > Tesseract > Stub
        try:
            return PaddleOcrEngine()
        except Exception:
            pass
        try:
            return EasyOcrEngine()
        except Exception:
            pass
        try:
            import pytesseract  # noqa: F401

            return TesseractOcrEngine()
        except Exception:
            return StubOcrEngine()
    return StubOcrEngine()
