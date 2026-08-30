"""Unit tests for restricted-zone and line-crossing geometry."""
import sys
from pathlib import Path

sys.path.append(str(Path(__file__).resolve().parent.parent))

from app.zone_utils import CountingLine, RestrictedZone


def test_zone_contains_point_inside():
    zone = RestrictedZone("test", [(0, 0), (10, 0), (10, 10), (0, 10)])
    assert zone.contains((5, 5)) is True


def test_zone_excludes_point_outside():
    zone = RestrictedZone("test", [(0, 0), (10, 0), (10, 10), (0, 10)])
    assert zone.contains((50, 50)) is False


def test_line_crossing_detected_once():
    line = CountingLine("test", (0, 5), (10, 5))
    assert line.has_crossed(1, (2, 0), (2, 10)) is True
    assert line.has_crossed(1, (2, 10), (2, 0)) is False


def test_line_not_crossed_when_segment_stays_on_one_side():
    line = CountingLine("test", (0, 5), (10, 5))
    assert line.has_crossed(2, (2, 0), (8, 0)) is False


def test_segment_crosses_uses_prev_curr_not_bbox():
    line = CountingLine("stop", (0, 5), (10, 5))
    assert line.segment_crosses((2, 0), (2, 10)) is True
    assert line.segment_crosses((2, 0), (3, 1)) is False
