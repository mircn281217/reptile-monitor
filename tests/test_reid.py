import copy
import csv

from metrics import read_tracks
from reid import (
    INFERRED_OVERLAP, LOST, MANUAL_SEED, MEASURED, REASSIGNED_FAR, add_manual_seed_prompt,
    carried_boxes, drop_foreign_spots, far_distance_limit, far_swap_pairs, hold_suppressed,
    mark_reassigned_far, match_boxes, match_held_boxes, prompt_known_box, prompt_points,
    prompts_on_seeded_frame,
    simulate_drops, update_last_measured, write_last_measured,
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


# ------------------------------------------------------- growing far distance
# 10 px/s and a 1000 px cap are the config.yaml values. 150 px stays the near limit.
# Segment 2: animal 3's first clear box is 178 px away (150 misses it; 4 s of
# growth reaches 190). Animal 2's named boxes are about 660 px away after a long
# gap. The cap stops a 1361 px cross-enclosure guess.


def test_distance_grows_with_absence_and_stops_at_the_cap():
    assert far_distance_limit(0, 150, 10, 1000) == 150
    assert far_distance_limit(4, 150, 10, 1000) == 190
    assert far_distance_limit(84, 150, 10, 1000) == 990
    assert far_distance_limit(200, 150, 10, 1000) == 1000


def test_far_box_matches_only_after_the_limit_grows():
    # Animal 2's last box, and the frame 110 detector box from segment 2 (~660 px).
    known = {2: [1490, 410, 1596, 520]}
    boxes = [[830, 389, 936, 494]]
    near, far, _ = match_held_boxes(
        boxes, known, {}, {2: far_distance_limit(0, 150, 10, 1000)}, MAX_DIST, MIN_IOU)
    assert near == {} and far == {}
    near, far, qualified = match_held_boxes(
        boxes, known, {}, {2: far_distance_limit(120, 150, 10, 1000)}, MAX_DIST, MIN_IOU)
    assert near == {}
    assert far == {2: 0}
    assert qualified[2] > MAX_DIST


def test_one_box_is_not_given_to_two_animals():
    # Both are inside the far limit. The closer animal gets the only box.
    held = {2: [0, 0, 10, 10], 3: [1490, 0, 1510, 10]}
    boxes = [[650, 0, 670, 10]]
    near, far, qualified = match_held_boxes(boxes, held, {}, {2: 1000, 3: 1000}, MAX_DIST, MIN_IOU)
    assert near == {}
    assert far == {2: 0}
    assert list(far.values()).count(0) == 1
    assert far_swap_pairs(qualified, near) == [(2, 3)]


def test_two_boxes_go_to_two_animals():
    held = {2: [0, 0, 10, 10], 3: [800, 0, 810, 10]}
    boxes = [[400, 0, 410, 10], [500, 0, 510, 10]]
    near, far, _ = match_held_boxes(boxes, held, {}, {2: 1000, 3: 1000}, MAX_DIST, MIN_IOU)
    assert near == {}
    assert set(far) == {2, 3}
    assert len(set(far.values())) == 2


def test_box_on_a_visible_animal_is_not_reassigned():
    held = {2: [0, 0, 10, 10]}
    visible = {1: [650, 0, 670, 10]}
    boxes = [[650, 0, 670, 10]]
    near, far, qualified = match_held_boxes(boxes, held, visible, {2: 1000}, MAX_DIST, MIN_IOU)
    assert near == {} and far == {} and qualified == {}


def test_reassigned_far_does_not_replace_last_measurement():
    last = {}
    update_last_measured(last, [measured_row(10, 2, (0, 0, 10, 10))])
    guess = mark_reassigned_far(measured_row(20, 2, (800, 0, 810, 10)))
    update_last_measured(last, [guess])
    assert last[2]["frame"] == 10
    assert guess["position_status"] == REASSIGNED_FAR
    assert guess["visible"] == 0
    assert guess["area"] == 0
    assert guess["cx"] == 805


def test_centre_inside_another_animals_box_is_dropped():
    # Animal 2's last box is the plant tortoise.
    last = {2: measured_row(10, 2, (1513, 431, 1581, 490))}
    before = copy.deepcopy(last)
    wobble = measured_row(29, 3, (1500, 450, 1588, 518))
    # About 217 px: over the 150 px warning, under the 400 px drop. Keep it.
    assert drop_foreign_spots([wobble], last, {3: (1328.0, 493.0)}, 400) == []
    assert wobble["position_status"] == MEASURED
    stolen = measured_row(29, 3, (1500, 450, 1588, 518))
    own = measured_row(29, 2, (1513, 431, 1581, 490))
    # About 844 px, over drop_step_px, and inside animal 2's box.
    assert drop_foreign_spots([stolen, own], last, {3: (700.0, 484.0)}, 400) == [(3, 2)]
    assert stolen["position_status"] == LOST
    assert stolen["cx"] == ""
    assert own["position_status"] == MEASURED
    assert last == before
    update_last_measured(last, [stolen])
    assert 3 not in last
    # Same landing, but the previous frame was not measured: keep it.
    stolen2 = measured_row(29, 3, (1500, 450, 1588, 518))
    assert drop_foreign_spots([stolen2], last, {}, 400) == []
    assert stolen2["position_status"] == MEASURED


def test_gradual_arrival_is_kept_and_sudden_jump_is_dropped():
    # Animal 2 is measured once, on the palm, and never again. Its box stays put.
    palm = (1513, 431, 1581, 490)
    rows = [measured_row(1, 2, palm)]
    # Animal 3 walks toward that box by 40 px each frame and ends inside it.
    x = 1200.0
    for frame in range(1, 12):
        rows.append(measured_row(frame, 3, (x, 460, x + 40, 500)))
        x += 40
    assert simulate_drops(rows, 400) == []
    # Palm-box wobble of about 200 px is kept. A jump of about 524 px is dropped.
    wobble = [
        measured_row(1, 2, palm),
        measured_row(1, 3, (1300, 460, 1340, 500)),
        measured_row(2, 3, (1500, 450, 1588, 518)),
    ]
    assert simulate_drops(wobble, 400) == []
    sudden = [
        measured_row(1, 2, palm),
        measured_row(1, 3, (980, 460, 1020, 500)),
        measured_row(2, 3, (1500, 450, 1588, 518)),
    ]
    dropped = simulate_drops(sudden, 400)
    assert [item["frame"] for item in dropped] == [2]
    assert dropped[0]["animal_id"] == 3
    assert dropped[0]["other"] == 2


def _write_tracks(path, rows):
    path.parent.mkdir(parents=True, exist_ok=True)
    fields = ["frame", "animal_id", "cx", "cy", "area", "x0", "y0", "x1", "y1", "visible", "position_status"]
    with path.open("w", newline="") as handle:
        writer = csv.DictWriter(handle, fieldnames=fields, extrasaction="ignore")
        writer.writeheader()
        writer.writerows(rows)


def test_jump_onto_an_older_segments_box_is_dropped(tmp_path):
    # Animal 2's palm box is from segment 1. Segment 6 never measures animal 2.
    # Segment 7 is not given that box unless it is carried across.
    palm = (1513, 431, 1581, 490)
    seg1 = tmp_path / "seg_001"
    seg6 = tmp_path / "seg_006"
    _write_tracks(seg1 / "tracks.csv", [measured_row(26, 2, palm)])
    _write_tracks(seg6 / "tracks.csv", [lost_row(frame, 2) for frame in range(1, 121)])
    # The folders in between exist, and none of them measured animal 2 either.
    for index in range(2, 6):
        _write_tracks(tmp_path / f"seg_{index:03d}" / "tracks.csv", [lost_row(1, 2)])
    carried = carried_boxes(seg6)
    assert 2 in carried
    assert [float(carried[2][key]) for key in ("x0", "y0", "x1", "y1")] == list(palm)
    # Same fact from the file the next segment reads, with no earlier folders beside it.
    alone = tmp_path / "saved"
    write_last_measured(alone, {2: carried[2]})
    assert 2 in carried_boxes(alone)

    # In the current segment animal 2 is never measured. Animal 3 jumps 790 px onto the palm.
    landing = measured_row(98, 3, (1475, 450, 1555, 522))  # centre (1515, 486), inside the palm box
    start = measured_row(97, 3, (685, 450, 765, 522))      # centre (725, 486), 790 px away
    current = [lost_row(97, 2), start, lost_row(98, 2), landing]
    assert simulate_drops(current, 400) == []
    carried_row = dict(carried[2])
    carried_row["frame"] = 96
    dropped = simulate_drops([carried_row] + current, 400)
    assert [item["frame"] for item in dropped] == [98]
    assert dropped[0]["animal_id"] == 3
    assert dropped[0]["other"] == 2


def test_manual_seed_adds_one_animal_and_keeps_the_mask_seeds():
    animals = {"prompts": [
        {"animal_id": 1, "frame": 0, "point_xy": [0, 0], "source": "previous_segment"},
        {"animal_id": 2, "frame": 0, "point_xy": [0, 0], "source": "previous_segment"},
        {"animal_id": 3, "frame": 0, "point_xy": [0, 0], "source": "previous_segment"},
        {"animal_id": 3, "frame": 1, "point_xy": [1331, 484], "source": "click"},
    ]}
    updated = add_manual_seed_prompt(animals, 2, 1, [(1510.0, 450.0), (1560.0, 470.0)])
    by_id = {}
    for prompt in updated["prompts"]:
        by_id.setdefault(prompt["animal_id"], []).append(prompt)
    assert set(by_id) == {1, 2, 3}
    assert by_id[1] == [animals["prompts"][0]]
    assert by_id[3] == animals["prompts"][2:]
    manual = [prompt for prompt in by_id[2] if prompt["source"] == MANUAL_SEED]
    assert len(manual) == 1
    assert manual[0]["points_xy"] == [[1510.0, 450.0], [1560.0, 470.0]]
    assert prompt_points(manual[0]) == [[1510.0, 450.0], [1560.0, 470.0]]
    assert prompt_known_box(manual[0]) == [1510.0, 450.0, 1560.0, 470.0]
    assert prompt_known_box({"point_xy": [10, 20]}) == [10.0, 20.0, 10.0, 20.0]
    # The old frame-1 click is dropped. The new click is the only one SAM uses.
    on_frame = {
        1: {"animal_id": 1, "frame": 1, "point_xy": [10, 10], "source": "click"},
        2: manual[0],
        3: {"animal_id": 3, "frame": 1, "point_xy": [1331, 484], "source": "click"},
    }
    assert list(prompts_on_seeded_frame(on_frame)) == [2]


def test_a_box_on_another_animals_spot_is_not_assigned():
    # The plant box is animal 2's. Animal 3 is close enough for a far match, and must not get it.
    held = {2: [1513, 431, 1581, 490], 3: [1200, 450, 1400, 540]}
    boxes = [[1510, 430, 1585, 495]]
    near, far, qualified = match_held_boxes(boxes, held, {}, {2: 1000, 3: 1000}, MAX_DIST, MIN_IOU)
    assert near == {2: 0}
    assert far == {}
    assert 3 not in qualified


def test_metrics_does_not_count_reassigned_far_as_measured(tmp_path):
    path = tmp_path / "tracks.csv"
    rows = [
        measured_row(1, 2, (0, 0, 10, 10)),
        mark_reassigned_far(measured_row(2, 2, (800, 0, 810, 10))),
    ]
    # Even if visible were left at 1, the status alone must keep it out of the positions.
    rows.append(mark_reassigned_far(measured_row(3, 2, (900, 0, 910, 10))))
    rows[-1]["visible"] = 1
    with path.open("w", newline="") as handle:
        writer = csv.DictWriter(handle, fieldnames=list(rows[0].keys()))
        writer.writeheader()
        writer.writerows(rows)
    points = read_tracks(path)["2"]["points"]
    assert points[0, 0] == rows[0]["cx"]
    assert points[1, 0] != points[1, 0]
    assert points[2, 0] != points[2, 0]
