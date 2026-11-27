import numpy as np
from zones import label_frames

SQUARE = [(0, 0), (10, 0), (10, 10), (0, 10)]

# ---- label_frames: measured vs inferred ----

NAN = (np.nan, np.nan)
LAMP_ONLY = {"lamp": SQUARE}


def test_label_frames_basic_with_hidden_gap():
    pts = np.array([(5, 5), (5, 5), NAN, NAN, (50, 50)], dtype=float)
    out = label_frames(pts, LAMP_ONLY, fps=1.0, max_hidden_s=10.0)
    assert out == ["lamp", "lamp", "lamp (inferred)", "lamp (inferred)", "outside"]


def test_label_frames_gives_up_after_max_hidden():
    pts = np.array([(5, 5), NAN, NAN, NAN, NAN], dtype=float)
    out = label_frames(pts, LAMP_ONLY, fps=1.0, max_hidden_s=2.0)
    # 1 s and 2 s since last seen are still inferred; 3 s and 4 s are too long
    assert out == ["lamp", "lamp (inferred)", "lamp (inferred)", "hidden", "hidden"]


def test_label_frames_hidden_before_first_sighting():
    pts = np.array([NAN, NAN, (5, 5)], dtype=float)
    assert label_frames(pts, LAMP_ONLY, fps=1.0) == ["hidden", "hidden", "lamp"]


def test_label_frames_uses_fps_to_measure_time():
    pts = np.array([(5, 5), NAN, NAN, NAN], dtype=float)
    # at 2 fps, 3 frames is 1.5 seconds, so max_hidden_s = 1.0 allows only the first two hidden frames
    out = label_frames(pts, LAMP_ONLY, fps=2.0, max_hidden_s=1.0)
    assert out == ["lamp", "lamp (inferred)", "lamp (inferred)", "hidden"]


def test_label_frames_outside_can_be_inferred_too():
    pts = np.array([(50, 50), NAN], dtype=float)
    assert label_frames(pts, LAMP_ONLY, fps=1.0) == ["outside", "outside (inferred)"]


def test_label_frames_first_zone_wins_on_overlap():
    zones = {"a": SQUARE, "b": [(5, 5), (15, 5), (15, 15), (5, 15)]}
    pts = np.array([(7, 7)], dtype=float)
    assert label_frames(pts, zones, fps=1.0) == ["a"]
