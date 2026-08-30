import sys
from pathlib import Path

sys.path.append(str(Path(__file__).resolve().parent.parent))

from app.direction import (
    angle_difference_deg,
    cardinal_from_heading,
    consistent_wrong_way,
    consistent_wrong_way_corrected,
    estimate_heading,
    estimate_heading_corrected,
    heading_from_displacement,
    PerspectiveCorrector,
)


def test_heading_east_is_zero():
    assert abs(heading_from_displacement(10, 0) - 0) < 1e-6
    assert cardinal_from_heading(0) == "east"


def test_heading_north_is_image_up():
    # Image y increases downward, so moving up is negative dy.
    heading = heading_from_displacement(0, -10)
    assert abs(heading - 90) < 1e-6
    assert cardinal_from_heading(heading) == "north"


def test_angle_difference_wraps():
    assert angle_difference_deg(10, 350) == 20
    assert angle_difference_deg(0, 180) == 180


def test_estimate_heading_needs_history():
    heading, disp = estimate_heading([(0, 0), (1, 0)], min_points=4)
    assert heading is None
    heading, disp = estimate_heading([(0, 0), (2, 0), (4, 0), (8, 0)], min_points=4)
    assert heading is not None
    assert abs(heading - 0) < 1
    assert disp > 0


def test_wrong_way_requires_temporal_consistency():
    # Moving west while expected east.
    points = [(100 - i * 5, 50) for i in range(12)]
    ok, actual, cardinal = consistent_wrong_way(
        points, expected_heading_deg=0.0, tolerance_deg=90.0, confirm_frames=6
    )
    assert ok is True
    assert cardinal == "west"

    too_short = [(100 - i * 5, 50) for i in range(3)]
    ok, _, _ = consistent_wrong_way(too_short, 0.0, 90.0, 6)
    assert ok is False


def test_matching_direction_is_not_wrong_way():
    points = [(i * 5, 50) for i in range(12)]
    ok, _, cardinal = consistent_wrong_way(points, 0.0, 90.0, 6)
    assert ok is False
    assert cardinal == "east"


# --- Perspective Corrector Tests ---

def test_perspective_corrector_identity():
    """With no points, the corrector should be identity (no-op)."""
    corrector = PerspectiveCorrector()
    assert corrector.identity is True
    points = [(100, 200), (300, 400)]
    warped = corrector.warp_points(points)
    assert warped == points


def test_perspective_corrector_with_valid_homography():
    """With valid 4-point pairs, corrector should warp points."""
    src = [[0, 0], [100, 0], [100, 100], [0, 100]]
    dst = [[0, 0], [200, 0], [200, 200], [0, 200]]  # 2x scale
    corrector = PerspectiveCorrector(src_points=src, dst_points=dst)
    assert corrector.identity is False
    warped = corrector.warp_point((50, 50))
    # Midpoint of src should map to midpoint of dst
    assert abs(warped[0] - 100.0) < 2.0
    assert abs(warped[1] - 100.0) < 2.0


def test_perspective_corrector_insufficient_points():
    """With fewer than 4 points, corrector should be identity."""
    corrector = PerspectiveCorrector(
        src_points=[[0, 0], [100, 0]],
        dst_points=[[0, 0], [200, 0]],
    )
    assert corrector.identity is True


def test_estimate_heading_corrected_without_corrector():
    """Without corrector, should behave like estimate_heading."""
    points = [(0, 0), (2, 0), (4, 0), (8, 0)]
    heading, disp = estimate_heading_corrected(points, corrector=None, min_points=4)
    assert heading is not None
    assert abs(heading - 0) < 1


def test_estimate_heading_corrected_with_corrector():
    """With a scaling corrector, heading should still be correct."""
    src = [[0, 0], [100, 0], [100, 100], [0, 100]]
    dst = [[0, 0], [200, 0], [200, 200], [0, 200]]
    corrector = PerspectiveCorrector(src_points=src, dst_points=dst)
    # Trajectory going east in pixel space -> still east in warped space
    points = [(i * 5, 50) for i in range(8)]
    heading, disp = estimate_heading_corrected(points, corrector=corrector, min_points=4)
    assert heading is not None
    assert abs(heading - 0) < 5  # still east


def test_consistent_wrong_way_corrected_with_corrector():
    """Perspective-corrected wrong-way detection should work."""
    src = [[0, 0], [100, 0], [100, 100], [0, 100]]
    dst = [[0, 0], [200, 0], [200, 200], [0, 200]]
    corrector = PerspectiveCorrector(src_points=src, dst_points=dst)
    # Moving west in pixel space while expected east
    points = [(100 - i * 5, 50) for i in range(12)]
    ok, _, cardinal = consistent_wrong_way_corrected(
        points, 0.0, 90.0, 6, corrector=corrector
    )
    assert ok is True
    assert cardinal == "west"

