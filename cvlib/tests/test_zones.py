import numpy as np
from zones import point_in_polygon, mask_overlap_fraction, zones_for_point

SQUARE = [(0, 0), (10, 0), (10, 10), (0, 10)]
TRIANGLE = [(0, 0), (10, 0), (0, 10)]


def test_point_clearly_inside_square():
    assert point_in_polygon((5, 5), SQUARE) is True


def test_point_clearly_outside_square():
    assert point_in_polygon((15, 5), SQUARE) is False
    assert point_in_polygon((-1, 5), SQUARE) is False


def test_triangle_diagonal():
    # (2, 2) is under the diagonal x + y = 10, (8, 8) is past it
    assert point_in_polygon((2, 2), TRIANGLE) is True
    assert point_in_polygon((8, 8), TRIANGLE) is False


def test_concave_polygon():
    # an "L" shape: the notch at (7, 7) is NOT inside
    L = [(0, 0), (10, 0), (10, 4), (4, 4), (4, 10), (0, 10)]
    assert point_in_polygon((2, 8), L) is True
    assert point_in_polygon((8, 2), L) is True
    assert point_in_polygon((7, 7), L) is False


def test_mask_overlap_fraction_half():
    mask = np.zeros((20, 20), dtype=bool)
    mask[5:15, 5:15] = True            # 100 pixels
    left_half = [(0, 0), (10, 0), (10, 20), (0, 20)]   # covers x 0..10 -> columns 5..9 of the mask
    frac = mask_overlap_fraction(mask, left_half)
    assert abs(frac - 0.5) < 0.1


def test_mask_overlap_fraction_none_and_all():
    mask = np.zeros((20, 20), dtype=bool)
    mask[2:6, 2:6] = True
    far = [(12, 12), (19, 12), (19, 19), (12, 19)]
    everything = [(0, 0), (19, 0), (19, 19), (0, 19)]
    assert mask_overlap_fraction(mask, far) == 0.0
    assert mask_overlap_fraction(mask, everything) > 0.99
    assert mask_overlap_fraction(np.zeros((20, 20), dtype=bool), everything) == 0.0


def test_zones_for_point_names():
    zones = {"lamp": SQUARE, "hide": [(20, 20), (30, 20), (30, 30), (20, 30)]}
    assert zones_for_point((5, 5), zones) == ["lamp"]
    assert zones_for_point((25, 25), zones) == ["hide"]
    assert zones_for_point((15, 15), zones) == []


def test_zones_can_overlap():
    zones = {"a": SQUARE, "b": [(5, 5), (15, 5), (15, 15), (5, 15)]}
    assert sorted(zones_for_point((7, 7), zones)) == ["a", "b"]
