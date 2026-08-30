"""
Geometry helpers that turn tracked points into security events.
Kept free of ML/CV so the layer is unit-testable without a GPU.
"""
from typing import List, Tuple

from shapely.geometry import LineString, Point, Polygon


class RestrictedZone:
    def __init__(self, name: str, polygon_points: List[Tuple[int, int]]):
        self.name = name
        self.polygon = Polygon(polygon_points)

    def contains(self, point: Tuple[float, float]) -> bool:
        return self.polygon.contains(Point(point))


class CountingLine:
    def __init__(self, name: str, p1: Tuple[int, int], p2: Tuple[int, int]):
        self.name = name
        self.p1 = p1
        self.p2 = p2
        self.line = LineString([p1, p2])
        self._crossed_ids = set()

    def segment_crosses(
        self, prev_point: Tuple[float, float], curr_point: Tuple[float, float]
    ) -> bool:
        """True when the movement segment from prev→curr crosses this line."""
        if prev_point == curr_point:
            return False
        segment = LineString([prev_point, curr_point])
        return bool(segment.crosses(self.line))

    def has_crossed(
        self,
        track_id: int,
        prev_point: Tuple[float, float],
        curr_point: Tuple[float, float],
    ) -> bool:
        """
        Returns True the FIRST time a given track_id's movement segment
        crosses the line. Subsequent calls for the same track_id return False
        so a single object isn't counted twice.
        """
        if track_id in self._crossed_ids:
            return False
        if self.segment_crosses(prev_point, curr_point):
            self._crossed_ids.add(track_id)
            return True
        return False

    def reset(self) -> None:
        self._crossed_ids.clear()


def crossing_used_bbox_overlap(
    bbox: Tuple[float, float, float, float], line: CountingLine
) -> bool:
    """Legacy-style AABB overlap with a line envelope. Prefer segment_crosses."""
    x1, y1, x2, y2 = bbox
    box = Polygon([(x1, y1), (x2, y1), (x2, y2), (x1, y2)])
    return bool(box.intersects(line.line))
