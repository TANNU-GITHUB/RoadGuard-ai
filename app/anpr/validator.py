"""Plate text normalization and validation. Uncertain OCR is not rewritten as fact."""
from __future__ import annotations

import re
from dataclasses import dataclass
from typing import Optional

# Common Indian private-vehicle pattern, plus a generic alphanumeric fallback check.
IN_PLATE_RE = re.compile(r"^[A-Z]{2}[0-9]{1,2}[A-Z]{1,3}[0-9]{1,4}$")
GENERIC_PLATE_RE = re.compile(r"^[A-Z0-9]{5,10}$")

CONFUSABLES = str.maketrans(
    {
        "O": "0",
        "I": "1",
        "B": "8",
    }
)


@dataclass
class ValidationResult:
    raw: str
    normalized: Optional[str]
    valid: Optional[bool]
    status: str
    notes: str


def normalize_text(raw: str) -> str:
    cleaned = re.sub(r"[^A-Za-z0-9]", "", raw or "").upper()
    return cleaned


def validate_plate(raw: str, ocr_confidence: Optional[float], min_conf: float) -> ValidationResult:
    raw = raw or ""
    normalized = normalize_text(raw)
    if not raw.strip():
        return ValidationResult(raw="", normalized=None, valid=None, status="EMPTY", notes="no_ocr_text")
    if ocr_confidence is None:
        return ValidationResult(
            raw=raw,
            normalized=normalized or None,
            valid=None,
            status="UNCONFIDENT",
            notes="ocr_confidence_missing; raw text preserved, not treated as a confirmed plate",
        )
    if ocr_confidence < min_conf:
        return ValidationResult(
            raw=raw,
            normalized=normalized or None,
            valid=None,
            status="UNCONFIDENT",
            notes="ocr_confidence_below_threshold; raw text preserved",
        )
    if not normalized:
        return ValidationResult(raw=raw, normalized=None, valid=False, status="INVALID", notes="no_alnum")
    if IN_PLATE_RE.match(normalized):
        return ValidationResult(raw=raw, normalized=normalized, valid=True, status="VALID", notes="indian_pattern")
    if GENERIC_PLATE_RE.match(normalized):
        return ValidationResult(raw=raw, normalized=normalized, valid=True, status="VALID", notes="generic_alnum")
    return ValidationResult(
        raw=raw,
        normalized=normalized,
        valid=False,
        status="INVALID",
        notes="failed_pattern_check",
    )
