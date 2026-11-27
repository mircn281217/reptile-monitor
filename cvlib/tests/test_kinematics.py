import numpy as np
from kinematics import speeds, classify_states


def test_speed_constant_motion():
    # moves 3 px right and 4 px down each frame -> 5 px per frame; at 2 fps that is 10 px/s
    pts = np.array([[0, 0], [3, 4], [6, 8], [9, 12]], dtype=float)
    s = speeds(pts, fps=2.0)
    assert s.shape == (3,)
    assert np.allclose(s, 10.0)


def test_speed_stationary():
    pts = np.array([[5, 5]] * 5, dtype=float)
    assert np.allclose(speeds(pts, fps=1.0), 0.0)


def test_speed_nan_gives_nan():
    pts = np.array([[0, 0], [np.nan, np.nan], [6, 8]], dtype=float)
    s = speeds(pts, fps=1.0)
    assert np.isnan(s[0]) and np.isnan(s[1])


def test_speed_smoothing_flattens_spike():
    pts = np.array([[0, 0], [1, 0], [2, 0], [12, 0], [13, 0], [14, 0]], dtype=float)
    raw = speeds(pts, fps=1.0)
    smooth = speeds(pts, fps=1.0, smooth=3)
    assert raw.max() == 10.0
    assert smooth.max() < raw.max()
    assert len(smooth) == len(raw)


def test_classify_basic_thresholds():
    sp = np.array([0.0, 0.5, 5.0, 6.0, 0.2])
    out = classify_states(sp, walk_thresh=3.0, still_thresh=1.0, min_run=1)
    assert out == ["stationary", "stationary", "walking", "walking", "stationary"]


def test_classify_nan_is_not_visible():
    sp = np.array([5.0, np.nan, 5.0])
    out = classify_states(sp, walk_thresh=3.0, still_thresh=1.0, min_run=1)
    assert out == ["walking", "not_visible", "walking"]


def test_classify_in_between_keeps_previous_state():
    # speeds between still_thresh and walk_thresh keep whatever state came before
    sp = np.array([0.0, 2.0, 2.0, 5.0, 2.0, 2.0])
    out = classify_states(sp, walk_thresh=3.0, still_thresh=1.0, min_run=1)
    assert out == ["stationary", "stationary", "stationary", "walking", "walking", "walking"]


def test_classify_removes_short_runs():
    # a single-sample burst of walking is noise when min_run = 3
    sp = np.array([0.0, 0.0, 0.0, 6.0, 0.0, 0.0, 0.0])
    out = classify_states(sp, walk_thresh=3.0, still_thresh=1.0, min_run=3)
    assert out == ["stationary"] * 7


def test_classify_keeps_long_runs():
    # every run is 3 samples long, so nothing is removed
    sp = np.array([0.0, 0.0, 0.0, 6.0, 6.0, 6.0, 0.0, 0.0, 0.0])
    out = classify_states(sp, walk_thresh=3.0, still_thresh=1.0, min_run=3)
    assert out == ["stationary"] * 3 + ["walking"] * 3 + ["stationary"] * 3


def test_classify_short_run_at_the_start_is_kept():
    # there is no earlier state to fall back on, so a short first run stays as it is
    sp = np.array([6.0, 0.0, 0.0, 0.0])
    out = classify_states(sp, walk_thresh=3.0, still_thresh=1.0, min_run=3)
    assert out == ["walking", "stationary", "stationary", "stationary"]
