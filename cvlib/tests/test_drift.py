import numpy as np
from drift import estimate_shift, is_drifted


def _scene(h=200, w=300, seed=0):
    rng = np.random.default_rng(seed)
    img = rng.random((h, w)).astype(np.float32)
    import cv2
    return cv2.GaussianBlur(img, (0, 0), 3)


def test_no_shift():
    ref = _scene()
    dx, dy = estimate_shift(ref, ref.copy())
    assert abs(dx) < 0.3 and abs(dy) < 0.3


def test_known_shift_right_and_down():
    ref = _scene()
    moved = np.roll(ref, shift=(3, 5), axis=(0, 1))      # content moves 5 px right, 3 px down
    dx, dy = estimate_shift(ref, moved)
    assert abs(dx - 5) < 0.6 and abs(dy - 3) < 0.6


def test_known_shift_left_and_up():
    ref = _scene(seed=1)
    moved = np.roll(ref, shift=(-4, -7), axis=(0, 1))
    dx, dy = estimate_shift(ref, moved)
    assert abs(dx + 7) < 0.6 and abs(dy + 4) < 0.6


def test_is_drifted_uses_distance_not_one_axis():
    assert is_drifted((0.5, 0.5), tol_px=3.0) is False
    assert is_drifted((3.0, 4.0), tol_px=3.0) is True      # distance 5
    assert is_drifted((0.0, -3.5), tol_px=3.0) is True
