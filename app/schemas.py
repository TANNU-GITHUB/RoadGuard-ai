"""Pydantic schemas for the public API."""
from __future__ import annotations

from typing import Any, Optional

from pydantic import BaseModel, Field


class ConfigUpdate(BaseModel):
    restricted_zone_points: list[list[int]] | None = None
    counting_line: list[list[int]] | None = None
    stop_line: list[list[int]] | None = None
    confidence_threshold: float | None = Field(default=None, ge=0.05, le=0.95)
    video_source: str | None = None
    traffic_signal: str | None = None
    expected_direction: str | None = None
    expected_direction_deg: float | None = None
    camera_id: str | None = None
    wrong_way_enabled: bool | None = None
    anpr_enabled: bool | None = None


class VideoRegister(BaseModel):
    camera_id: str = Field(min_length=1, max_length=64)
    name: str | None = None
    source: str = Field(min_length=1)
    location: str | None = None
    expected_direction: str | None = None
    expected_direction_deg: float | None = None
    enabled: bool = True


class AnalysisStart(BaseModel):
    camera_id: str | None = None
    source: str | None = None


class EventReview(BaseModel):
    review_status: str = Field(pattern="^(CONFIRMED|REJECTED|REVIEW_REQUIRED)$")
    reason: str | None = Field(default=None, max_length=500)


class EventOut(BaseModel):
    id: int
    event_type: str
    camera_id: str
    track_id: int | None = None
    timestamp: str
    vehicle_class: str | None = None
    plate: str | None = None
    confidence: float | None = None
    pipeline_status: str
    review_status: str
    evidence_path: str | None = None
    metadata: Any = None
    component_scores: Any = None
    suppression_reason: str | None = None
    review_reason: str | None = None
    review_timestamp: str | None = None
    created_at: str | None = None
    plate_raw: str | None = None
