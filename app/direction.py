"""Trajectory direction estimation — never inferred from a single frame."""
from __future__ import annotations

import math
from typing import Iterable, Optional, Sequence, Tuple

import cv2
import numpy as np

Point = Tuple[float, float]

CARDINALS = (
    ("east", 0.0),
    ("north", 90.0),
    ("west", 180.0),
    ("south", 270.0),
)


def _unwrap_deg(angle: float) -> float:
    a = angle % 360.0
    if a < 0:
        a += 360.0
    return a


def angle_difference_deg(a: float, b: float) -> float:
    """Smallest absolute difference between two headings in degrees [0, 180]."""
    d = abs(_unwrap_deg(a) - _unwrap_deg(b)) % 360.0
    return min(d, 360.0 - d)


def heading_from_displacement(dx: float, dy: float) -> float:
    """
    Image coordinates: +x right, +y down.
    Convert to mathematical heading: 0° = east (right), 90° = north (up).
    """
    return _unwrap_deg(math.degrees(math.atan2(-dy, dx)))


def cardinal_from_heading(heading_deg: float) -> str:
    heading = _unwrap_deg(heading_deg)
    best_name = "east"
    best_diff = 999.0
    for name, deg in CARDINALS:
        diff = angle_difference_deg(heading, deg)
        if diff < best_diff:
            best_diff = diff
            best_name = name
    return best_name


def heading_from_name(name: str) -> float:
    lookup = {n: d for n, d in CARDINALS}
    key = name.lower().strip()
    if key in lookup:
        return lookup[key]
    raise ValueError(f"Unknown direction name: {name}")


def estimate_heading(points: Sequence[Point], min_points: int = 4) -> Tuple[float | None, float]:
    """
    Estimate heading from a trajectory using first-to-last displacement
    over the history window. Returns (heading_deg, displacement_px).
    None heading if the track is too short or nearly stationary.
    """
    if len(points) < min_points:
        return None, 0.0
    x0, y0 = points[0]
    x1, y1 = points[-1]
    dx, dy = x1 - x0, y1 - y0
    disp = math.hypot(dx, dy)
    if disp < 1e-6:
        return None, disp
    return heading_from_displacement(dx, dy), disp


def window_displacement(points: Sequence[Point]) -> float:
    if len(points) < 2:
        return 0.0
    return math.hypot(points[-1][0] - points[0][0], points[-1][1] - points[0][1])


def consecutive_headings(points: Sequence[Point]) -> list[float]:
    headings = []
    for i in range(1, len(points)):
        dx = points[i][0] - points[i - 1][0]
        dy = points[i][1] - points[i - 1][1]
        if math.hypot(dx, dy) < 1.0:
            continue
        headings.append(heading_from_displacement(dx, dy))
    return headings


def consistent_wrong_way(
    points: Sequence[Point],
    expected_heading_deg: float,
    tolerance_deg: float,
    confirm_frames: int,
) -> Tuple[bool, float | None, str | None]:
    """
    Require temporal consistency: enough consecutive motion samples whose
    heading is opposite the expected road direction (angle diff > 180-tolerance
    is too strict; we treat as wrong-way when diff > tolerance, default 90°
    meaning the vehicle is not traveling with traffic).
    """
    headings = consecutive_headings(points)
    if len(headings) < confirm_frames:
        overall, _ = estimate_heading(points, min_points=max(4, confirm_frames))
        return False, overall, cardinal_from_heading(overall) if overall is not None else None

    recent = headings[-confirm_frames:]
    mismatches = [
        h for h in recent if angle_difference_deg(h, expected_heading_deg) > tolerance_deg
    ]
    overall, _ = estimate_heading(points, min_points=4)
    actual_cardinal = cardinal_from_heading(overall) if overall is not None else None
    return len(mismatches) >= confirm_frames, overall, actual_cardinal


def expected_cardinal(name: str | None, deg: float | None) -> Tuple[str, float]:
    if name:
        try:
            return name.lower(), heading_from_name(name)
        except ValueError:
            pass
    heading = 0.0 if deg is None else float(deg)
    return cardinal_from_heading(heading), heading


# ---------------------------------------------------------------------------
# Perspective correction — resolves the "calibrated 2D plane" limitation
# ---------------------------------------------------------------------------

class PerspectiveCorrector:
    """Warps pixel coordinates into a bird's-eye-view plane using a homography.

    Users supply 4 source points (pixel coordinates of a known rectangle in the
    camera image, e.g. lane markings) and 4 destination points (the corresponding
    real-world rectangle in a top-down coordinate system).

    When no points are supplied the corrector is a no-op (``identity=True``).
    """

    def __init__(
        self,
        src_points: Sequence[Sequence[float]] | None = None,
        dst_points: Sequence[Sequence[float]] | None = None,
    ):
        self.identity = True
        self._matrix: Optional[np.ndarray] = None
        if src_points and dst_points:
            if len(src_points) < 4 or len(dst_points) < 4:
                return  # not enough points — stay identity
            src = np.array(src_points[:4], dtype=np.float32)
            dst = np.array(dst_points[:4], dtype=np.float32)
            M, _mask = cv2.findHomography(src, dst)
            if M is not None:
                self._matrix = M
                self.identity = False

    def warp_points(self, points: Sequence[Point]) -> list[Point]:
        """Transform a sequence of (x, y) pixel points into the bird's-eye frame."""
        if self.identity or self._matrix is None or not points:
            return list(points)
        arr = np.array([[p[0], p[1]] for p in points], dtype=np.float32).reshape(-1, 1, 2)
        warped = cv2.perspectiveTransform(arr, self._matrix)
        return [(float(w[0][0]), float(w[0][1])) for w in warped]

    def warp_point(self, pt: Point) -> Point:
        """Transform a single (x, y) pixel point."""
        if self.identity or self._matrix is None:
            return pt
        result = self.warp_points([pt])
        return result[0]


def estimate_heading_corrected(
    points: Sequence[Point],
    corrector: PerspectiveCorrector | None = None,
    min_points: int = 4,
) -> Tuple[float | None, float]:
    """Like ``estimate_heading`` but warps through the corrector first."""
    if corrector and not corrector.identity:
        points = corrector.warp_points(points)
    return estimate_heading(points, min_points=min_points)


def consistent_wrong_way_corrected(
    points: Sequence[Point],
    expected_heading_deg: float,
    tolerance_deg: float,
    confirm_frames: int,
    corrector: PerspectiveCorrector | None = None,
) -> Tuple[bool, float | None, str | None]:
    """Like ``consistent_wrong_way`` but warps through the corrector first."""
    if corrector and not corrector.identity:
        points = corrector.warp_points(points)
    return consistent_wrong_way(points, expected_heading_deg, tolerance_deg, confirm_frames)
