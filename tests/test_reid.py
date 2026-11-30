import copy

from reid import (
    INFERRED_OVERLAP, LOST, MEASURED, hold_suppressed, match_boxes, update_last_measured,
)


def measured_row(frame, animal_id, box):
    x0, y0, x1, y1 = box
    return {"frame": frame, "t_seconds": frame - 1, "animal_id": animal_id,
            "cx": (x0 + x1) / 2, "cy": (y0 + y1) / 2, "area": 500,
            "x0": x0, "y0": y0, "x1": x1, "y1": y1, "visible": 1, "position_status": MEASURED}


def lost_row(frame, animal_id):
    return {"frame": frame, "t_seconds": frame - 1, "animal_id": animal_id,
            "cx": "", "cy": "", "area": 0, "x0": "", "y0": "", "x1": "", "y1": "",
            "visible": 0, "position_status": LOST}


# ------------------------------------------------------------ hold_suppressed

def test_hold_returns_last_measured_box_as_inferred():
    last = measured_row(65, 2, (1500, 440, 1560, 490))
    held = hold_suppressed(lost_row(66, 2), last)
    assert held["position_status"] == INFERRED_OVERLAP
    assert held["visible"] == 0
    assert held["area"] == 0
    assert (held["x0"], held["y0"], held["x1"], held["y1"]) == (1500, 440, 1560, 490)
    assert (held["cx"], held["cy"]) == (1530, 465)
    assert (held["frame"], held["t_seconds"], held["animal_id"]) == (66, 65, 2)


def test_hold_does_not_change_inputs():
    last = measured_row(65, 2, (1500, 440, 1560, 490))
    row = lost_row(66, 2)
    last_before, row_before = copy.deepcopy(last), copy.deepcopy(row)
    hold_suppressed(row, last)
    assert last == last_before
    assert row == row_before


def test_hold_without_measurement_stays_lost():
    held = hold_suppressed(lost_row(3, 4), None)
    assert held["position_status"] == LOST
    assert held["visible"] == 0
    assert held["cx"] == ""


def test_held_rows_never_overwrite_last_measurement():
    last = {}
    update_last_measured(last, [measured_row(65, 2, (1500, 440, 1560, 490))])
    for frame in (66, 67, 68):
        held = hold_suppressed(lost_row(frame, 2), last.get(2))
        update_last_measured(last, [held, lost_row(frame, 2)])
    assert last[2]["frame"] == 65
    assert last[2]["position_status"] == MEASURED


def test_new_measurement_replaces_last():
    last = {}
    update_last_measured(last, [measured_row(10, 1, (0, 0, 10, 10))])
    update_last_measured(last, [measured_row(11, 1, (5, 5, 15, 15))])
    assert last[1]["frame"] == 11


def test_update_last_measured_copies_rows():
    row = measured_row(10, 1, (0, 0, 10, 10))
    last = {}
    update_last_measured(last, [row])
    row["x0"] = 999
    assert last[1]["x0"] == 0


def test_hold_works_on_csv_strings():
    last = {key: str(value) for key, value in measured_row(65, 2, (1500, 440, 1560, 490)).items()}
    held = hold_suppressed(lost_row(66, 2), last)
    assert held["x0"] == "1500"
    assert held["position_status"] == INFERRED_OVERLAP


# ---------------------------------------------------------------- match_boxes

MIN_IOU, MAX_DIST = 0.1, 150


def test_match_by_iou():
    known = {1: [0, 0, 100, 100], 2: [500, 500, 600, 600]}
    boxes = [[505, 505, 605, 605], [2, 2, 102, 102]]
    assert match_boxes(boxes, known, MIN_IOU, MAX_DIST) == {1: 1, 2: 0}


def test_match_by_distance_when_no_overlap():
    known = {1: [0, 0, 100, 100]}
    boxes = [[120, 0, 220, 100]]  # IoU 0, centres 120 px apart
    assert match_boxes(boxes, known, MIN_IOU, MAX_DIST) == {1: 0}


def test_far_box_without_overlap_gets_no_id():
    known = {1: [0, 0, 100, 100]}
    boxes = [[400, 0, 500, 100]]  # IoU 0, 400 px apart
    assert match_boxes(boxes, known, MIN_IOU, MAX_DIST) == {}


def test_each_box_gets_at_most_one_id():
    # Both IDs' last boxes sit on the same detection (the clip2 / frame-66 case).
    known = {2: [1500, 440, 1560, 490], 3: [1400, 400, 1520, 480]}
    boxes = [[1405, 402, 1522, 482]]
    result = match_boxes(boxes, known, MIN_IOU, MAX_DIST)
    assert result == {3: 0}
    assert list(result.values()).count(0) == 1


def test_each_id_gets_at_most_one_box():
    known = {1: [0, 0, 100, 100]}
    boxes = [[0, 0, 100, 100], [5, 5, 105, 105]]
    result = match_boxes(boxes, known, MIN_IOU, MAX_DIST)
    assert result == {1: 0}


def test_best_pairs_first_not_id_order():
    # Box 0 is ID 1's best box (score 1.0 vs 0.33), so going in ID order would give
    # it to ID 1 and leave ID 2 with nothing. ID 2 fits box 0 better still (1.75).
    known = {1: [0, 0, 100, 100], 2: [60, 0, 160, 100]}
    boxes = [[50, 0, 150, 100], [-100, 0, 0, 100]]
    assert match_boxes(boxes, known, MIN_IOU, MAX_DIST) == {1: 1, 2: 0}


def test_leftover_box_gets_no_id():
    known = {1: [0, 0, 100, 100]}
    boxes = [[0, 0, 100, 100], [1000, 1000, 1100, 1100]]
    result = match_boxes(boxes, known, MIN_IOU, MAX_DIST)
    assert result == {1: 0}
    assert 1 not in result.values()


def test_id_without_box_keeps_last_known_position():
    known = {1: [0, 0, 100, 100], 2: [800, 800, 900, 900]}
    known_before = copy.deepcopy(known)
    result = match_boxes([[0, 0, 100, 100]], known, MIN_IOU, MAX_DIST)
    assert result == {1: 0}
    assert known == known_before


def test_no_boxes_or_no_ids():
    assert match_boxes([], {1: [0, 0, 10, 10]}, MIN_IOU, MAX_DIST) == {}
    assert match_boxes([[0, 0, 10, 10]], {}, MIN_IOU, MAX_DIST) == {}


def test_ties_are_repeatable():
    known = {1: [0, 0, 100, 100], 2: [0, 0, 100, 100]}
    boxes = [[0, 0, 100, 100]]
    assert match_boxes(boxes, known, MIN_IOU, MAX_DIST) == {1: 0}
