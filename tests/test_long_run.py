"""Splitting, stacking and resume rules for scripts/run_long.py.

No video and no tracker. The slow parts stay out of these tests.
"""

import json
import sys
from pathlib import Path

import pytest

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "scripts"))
import run_long as batch

# Length of ~/Downloads/IMG_8854.MOV, from ffprobe. Not read here.
VIDEO_S = 2947.988333
COLS = [
    "frame", "t_seconds", "animal_id", "cx", "cy", "area",
    "x0", "y0", "x1", "y1", "visible", "position_status",
]


def measured(frame, animal, cx, cy, t=None):
    return {
        "frame": frame, "t_seconds": frame - 1 if t is None else t, "animal_id": animal,
        "cx": cx, "cy": cy, "area": 10, "x0": cx, "y0": cy, "x1": cx, "y1": cy,
        "visible": 1, "position_status": "measured",
    }


def lost(frame, animal, t=None):
    return {
        "frame": frame, "t_seconds": frame - 1 if t is None else t, "animal_id": animal,
        "cx": "", "cy": "", "area": 0, "x0": "", "y0": "", "x1": "", "y1": "",
        "visible": 0, "position_status": "lost",
    }


def inferred(frame, animal, cx, cy):
    row = measured(frame, animal, cx, cy)
    row["visible"] = 0
    row["area"] = 0
    row["position_status"] = "inferred_overlap"
    return row


def reassigned(frame, animal, cx, cy):
    row = measured(frame, animal, cx, cy)
    row["visible"] = 0
    row["area"] = 0
    row["position_status"] = "reassigned_far"
    return row


# ------------------------------------------------------------------- split


def test_exact_multiple_has_no_empty_tail():
    assert batch.segment_spans(240, 120) == [(0.0, 120.0), (120.0, 120.0)]


def test_short_tail_is_kept():
    spans = batch.segment_spans(250, 120)
    assert len(spans) == 3
    assert spans[2][0] == pytest.approx(240)
    assert spans[2][1] == pytest.approx(10)
    assert batch.estimate_frame_count(spans[2][1], 1) == 10


def test_frame_count_matches_the_short_clips():
    assert batch.estimate_frame_count(120, 1) == 120
    assert batch.estimate_frame_count(10, 1) == 10
    assert batch.estimate_frame_count(67.988, 1) == 68
    assert batch.estimate_frame_count(1, 1) == 1


def test_this_video_plan():
    plan = batch.build_plan(VIDEO_S, 120, 1)
    assert len(plan) == 25
    assert plan[0]["name"] == "seg_001"
    assert plan[0]["frames_est"] == 120
    assert plan[-1]["name"] == "seg_025"
    assert plan[-1]["start_s"] == pytest.approx(2880)
    assert plan[-1]["length_s"] == pytest.approx(67.988333)
    assert plan[-1]["frames_est"] == 68
    assert sum(item["frames_est"] for item in plan) == 24 * 120 + 68
    text = batch.format_plan(
        "video.mov", VIDEO_S, 120, 1, plan, 10, "data/long", "out/long", "reid",
    )
    assert "seg_001" in text and "seg_025" in text
    assert "frames ~120" in text and "frames ~68" in text
    assert "8h 11m" in text
    assert "overlap_mode: reid on every segment, including segment 1" in text


def test_progress_line_and_time_left():
    assert batch.progress_line(3, 11, 120, 600) == (
        "segment 3 of 11, elapsed 2m 0s, estimated time left 10m 0s"
    )
    assert batch.seconds_left(0, 0, 120, 10) == 1200
    # Once a segment has been timed, the guess is replaced by that rate.
    assert batch.seconds_left(120, 600, 120, 10) == 600


# ------------------------------------------------------------------- animals carried forward


def test_carried_animals_drop_old_clicks():
    animals = {"prompts": [
        {"animal_id": 1, "frame": 1, "box_xyxy": [1, 2, 3, 4], "source": "detector"},
        {"animal_id": 1, "frame": 61, "point_xy": [9, 9], "source": "reprompt"},
        {"animal_id": 2, "frame": 1, "point_xy": [4, 5], "source": "click"},
    ]}
    carried = batch.carried_animals(animals)
    assert [item["animal_id"] for item in carried["prompts"]] == [1, 2]
    assert [item["frame"] for item in carried["prompts"]] == [0, 0]
    assert all(item["source"] == "previous_segment" for item in carried["prompts"])
    assert "box_xyxy" not in carried["prompts"][0]
    # The confirmed file for segment 1 is left as it was.
    assert animals["prompts"][1]["frame"] == 61
    assert animals["prompts"][1]["point_xy"] == [9, 9]


def test_segment_config_uses_reid_and_absolute_paths(tmp_path):
    repo = tmp_path / "repo"
    (repo / "checkpoints").mkdir(parents=True)
    base = {
        "frames_dir": "data/frames",
        "detections_path": "out/detections.json",
        "overlays_dir": "out/overlays",
        "source_video": "~/Downloads/IMG_8854.MOV",
        "tracking": {
            "sam2_checkpoint": "checkpoints/sam2.pt",
            "sam2_config": "configs/sam2.1/sam2.1_hiera_t.yaml",
            "overlap_mode": "drop",
            "review_dir": "out/review",
            "tracks_path": "out/tracks.csv",
            "masks_dir": "out/masks",
            "track_overlays_dir": "out/track_overlays",
        },
        "long": {"segment_seconds": 120},
    }
    dest = tmp_path / "seg" / "config.yaml"
    frames = tmp_path / "frames"
    work = tmp_path / "seg"
    batch.write_segment_config(base, repo, dest, frames, work, "reid")
    saved = json.loads(json.dumps(__import__("yaml").safe_load(dest.read_text())))
    assert "long" not in saved
    assert saved["tracking"]["overlap_mode"] == "reid"
    assert saved["tracking"]["sam2_config"] == "configs/sam2.1/sam2.1_hiera_t.yaml"
    assert Path(saved["frames_dir"]).is_absolute()
    assert Path(saved["tracking"]["sam2_checkpoint"]) == (repo / "checkpoints" / "sam2.pt").resolve()
    # The in-memory config the caller keeps is unchanged.
    assert base["tracking"]["overlap_mode"] == "drop"


# ------------------------------------------------------------------- resume


def write_tracks(path: Path, rows: list[dict]) -> None:
    batch.write_csv(path, rows, COLS)


def test_resume_skips_only_a_finished_file(tmp_path):
    rows = []
    for frame in range(1, 6):
        rows.append(measured(frame, 1, 10, 10))
        rows.append(measured(frame, 2, 20, 20))
    path = tmp_path / "tracks.csv"
    write_tracks(path, rows)
    assert batch.tracks_are_finished(path, 5)

    # A crash that stops before the last frame must not be treated as done.
    write_tracks(path, [row for row in rows if not (row["frame"] == 5 and row["animal_id"] == 2)])
    assert not batch.tracks_are_finished(path, 5)

    write_tracks(path, [])
    assert not batch.tracks_are_finished(path, 5)
    assert not batch.tracks_are_finished(tmp_path / "missing.csv", 5)


def test_extract_marker_must_match(tmp_path):
    info = {"start_s": 120.0, "length_s": 120.0, "fps": 1, "video": "/v.mov"}
    assert batch.same_extract(info, 120, 120, 1, "/v.mov")
    assert not batch.same_extract(info, 240, 120, 1, "/v.mov")
    assert not batch.same_extract(info, 120, 120, 2, "/v.mov")
    assert not batch.same_extract({}, 120, 120, 1, "/v.mov")


# ------------------------------------------------------------------- merge


def test_merge_time_is_continuous_and_frames_do_not_interleave():
    first = [measured(frame, 1, 10, 10) for frame in range(1, 121)]
    # Same local frame numbers as the first segment. They must not be shuffled together.
    second = [measured(frame, 1, 400, 10) for frame in range(1, 11)]
    merged = batch.merge_tracks([("seg_001", 0.0, first), ("seg_002", 120.0, second)], fps=1)
    times = [row["t_seconds"] for row in merged]
    frames = [row["frame"] for row in merged]
    assert times[0] == 0
    assert times[119] == 119
    assert times[120] == 120
    assert times[-1] == 129
    assert frames == list(range(1, 131))
    assert [row["segment_frame"] for row in merged][120] == 1
    assert merged[120]["segment"] == "seg_002"
    # What metrics.py does: sort by frame, then each step is one second.
    ordered = sorted(merged, key=lambda row: int(row["frame"]))
    assert [row["t_seconds"] for row in ordered] == list(range(0, 130))


def test_merge_keeps_inferred_separate_from_measured():
    rows = [inferred(1, 1, 10, 20), measured(1, 2, 30, 40)]
    merged = batch.merge_tracks([("seg_002", 120.0, rows)], fps=1)
    by_id = {int(row["animal_id"]): row for row in merged}
    assert by_id[1]["position_status"] == "inferred_overlap"
    assert by_id[1]["visible"] == 0
    assert by_id[2]["position_status"] == "measured"
    assert by_id[1]["t_seconds"] == 120
    assert by_id[2]["t_seconds"] == 120
    assert "total" not in by_id[1]
    stats = batch.status_fractions(merged, 1)
    assert stats["frac_inferred_overlap"] == 1
    assert stats["frac_measured"] == 0
    assert stats["frac_lost"] == 0


def test_small_move_is_not_a_jump_and_exact_limit_is_not_either():
    prev = [measured(120, 1, 0, 0)]
    nxt = [measured(1, 1, 200, 0)]
    assert batch.jump_distance(prev, nxt, 1) == 200
    assert batch.quality_notes("seg_002", 1, 0.0, 0.2, False, 200, 200) == []
    far = [measured(1, 1, 201, 0)]
    assert batch.jump_distance(prev, far, 1) == 201
    notes = batch.quality_notes("seg_002", 1, 0.0, 0.2, True, 201, 200)
    assert "ID jump" in notes[0]


def test_lost_boundary_is_not_called_a_jump():
    prev = [lost(120, 1)]
    nxt = [measured(1, 1, 900, 100)]
    assert batch.jump_distance(prev, nxt, 1) is None


def test_lost_warning_is_only_above_20_percent():
    assert batch.quality_notes("seg_001", 2, 0.2, 0.2, False, None, 200) == []
    notes = batch.quality_notes("seg_001", 2, 0.3, 0.2, False, None, 200)
    assert "lost " in notes[0]
    assert "30.0%" in notes[0]


def lay_segment(root: Path, index: int, rows: list[dict], drift: dict | None = None) -> dict:
    item = {
        "index": index,
        "name": batch.segment_name(index),
        "start_s": (index - 1) * 120.0,
        "length_s": 120.0,
        "frames_est": max(int(row["frame"]) for row in rows),
        "frames_dir": root / "frames" / batch.segment_name(index),
        "work": root / "out" / batch.segment_name(index),
    }
    item["frames_dir"].mkdir(parents=True)
    for number in range(1, item["frames_est"] + 1):
        (item["frames_dir"] / f"{number:05d}.jpg").write_bytes(b"x")
    write_tracks(item["work"] / "tracks.csv", rows)
    if drift is not None:
        (item["work"] / "summary.json").write_text(json.dumps({"drift": drift}))
    return item


def test_report_flags_loss_and_id_jump_without_adding_times(tmp_path):
    seg1 = []
    seg2 = []
    for frame in range(1, 11):
        seg1.append(measured(frame, 1, 100, 100))
        # Animal 2 is lost on exactly 2 of 10 frames: 20%, which must not warn.
        # The last frame stays measured so the cut can be checked for a jump.
        seg1.append(lost(frame, 2) if frame in (2, 3) else measured(frame, 2, 50, 50))
        seg2.append(measured(frame, 1, 900 if frame == 1 else 100, 100))
        # Animal 2 is lost on 3 of 10 frames. Frame 1 is measured, close to where it was.
        seg2.append(lost(frame, 2) if frame in (2, 3, 4) else measured(frame, 2, 50, 50))
    plan = [
        lay_segment(tmp_path, 1, seg1, {"checked": True, "worst_shift_px": 1.2, "drifted": False}),
        lay_segment(tmp_path, 2, seg2, {"checked": True, "worst_shift_px": 4.5, "drifted": False}),
    ]
    assert batch.segment_is_finished(plan[0])
    assert batch.segment_is_finished(plan[1])
    table, warnings = batch.build_report(plan, jump_limit=200, lost_limit=0.2)
    by_key = {(row["segment"], int(row["animal_id"])): row for row in table}
    assert by_key[("seg_001", 1)]["id_jump"] == ""
    assert by_key[("seg_001", 2)]["frac_lost"] == 0.2
    assert by_key[("seg_001", 2)]["warning"] == ""
    assert by_key[("seg_002", 1)]["id_jump"] == "yes"
    assert by_key[("seg_002", 1)]["jump_px"] == 800
    assert by_key[("seg_002", 2)]["frac_lost"] == 0.3
    assert by_key[("seg_002", 2)]["id_jump"] == "no"
    assert by_key[("seg_001", 1)]["drift_checked"] is True
    assert by_key[("seg_001", 1)]["worst_shift_px"] == 1.2
    assert any("ID jump" in note for note in warnings)
    assert any("lost " in note and "seg_002" in note for note in warnings)
    assert not any("seg_001" in note and "lost " in note for note in warnings)
    # Seen and inferred are not folded into one total.
    assert "total" not in table[0]
    assert "frac_measured" in table[0] and "frac_inferred_overlap" in table[0] and "frac_lost" in table[0]


def rows_for(animal, lost_frames, n=10, status_for_rest="measured"):
    rows = []
    for frame in range(1, n + 1):
        if frame in lost_frames:
            rows.append(lost(frame, animal))
        elif status_for_rest == "inferred_overlap":
            rows.append(inferred(frame, animal, 10, 10))
        else:
            rows.append(measured(frame, animal, 10, 10))
    return rows


def test_reassigned_far_is_counted_on_its_own_and_not_as_lost():
    rows = []
    for frame in range(1, 11):
        if frame <= 2:
            rows.append(measured(frame, 2, 100, 100))
        elif frame <= 5:
            rows.append(reassigned(frame, 2, 800, 100))
        else:
            rows.append(lost(frame, 2))
    stats = batch.status_fractions(rows, 2)
    assert stats["frac_measured"] == 0.2
    assert stats["frac_reassigned_far"] == 0.3
    assert stats["reassigned_rows"] == 3
    assert stats["frac_lost"] == 0.5


def test_swap_warning_when_animals_2_and_3_are_both_far(tmp_path):
    seg1 = []
    seg2 = []
    for frame in range(1, 5):
        seg1.append(measured(frame, 2, 1543, 465))
        seg1.append(measured(frame, 3, 12, 602))
        seg2.append(reassigned(frame, 2, 883, 442))
        seg2.append(reassigned(frame, 3, 912, 423))
    plan = [lay_segment(tmp_path, 1, seg1), lay_segment(tmp_path, 2, seg2)]
    table, warnings = batch.build_report(plan, jump_limit=200, lost_limit=0.2, near_px=150)
    by_key = {(row["segment"], int(row["animal_id"])): row for row in table}
    assert by_key[("seg_002", 2)]["reassigned_rows"] == 4
    assert by_key[("seg_002", 3)]["reassigned_rows"] == 4
    assert "animal 2 and animal 3" in by_key[("seg_002", 2)]["warning"]
    assert "could have swapped" in by_key[("seg_002", 2)]["warning"]
    assert "could have swapped" in by_key[("seg_002", 3)]["warning"]
    assert any("could have swapped" in note for note in warnings)


def test_one_far_animal_is_not_called_a_swap(tmp_path):
    rows = []
    for frame in range(1, 4):
        rows.append(measured(frame, 2, 100, 100) if frame == 1 else reassigned(frame, 2, 900, 100))
        rows.append(measured(frame, 3, 10, 10))
    table, warnings = batch.build_report(
        [lay_segment(tmp_path, 1, rows)], jump_limit=200, lost_limit=0.2, near_px=150)
    assert all("could have swapped" not in row["warning"] for row in table)
    assert not any("could have swapped" in note for note in warnings)


def test_flags_file_warns_when_both_could_take_the_box(tmp_path):
    # Only animal 2 was given the box. The flags file says animal 3 could have had it too.
    rows = []
    for frame in range(1, 4):
        rows.append(measured(frame, 2, 1543, 465) if frame == 1 else reassigned(frame, 2, 883, 442))
        rows.append(measured(frame, 3, 12, 602))
    item = lay_segment(tmp_path, 1, rows)
    (item["work"] / "reid_flags.json").write_text(json.dumps({"swap_pairs": [[2, 3]]}))
    table, warnings = batch.build_report([item], jump_limit=200, lost_limit=0.2, near_px=150)
    notes = {int(row["animal_id"]): row["warning"] for row in table}
    assert "could have swapped" in notes[2]
    assert "could have swapped" in notes[3]
    assert any("could have swapped" in note for note in warnings)


def test_reassigned_count_is_added_beside_the_metrics(tmp_path):
    summary = tmp_path / "summary.json"
    tracks = tmp_path / "tracks.csv"
    summary.write_text(json.dumps({
        "animals": {"2": {"frames_visible": 1, "seconds_by_state": {"still": 1.0}}},
    }))
    write_tracks(tracks, [reassigned(1, 2, 800, 100), measured(2, 2, 10, 10)])
    counts = batch.write_reassigned_summary(summary, tracks)
    data = json.loads(summary.read_text())
    assert data["animals"]["2"]["frames_visible"] == 1
    assert data["animals"]["2"]["seconds_by_state"]["still"] == 1.0
    assert counts["rows"] == 1
    assert data["reassigned_far"]["by_animal"]["2"] == 1


def plant_box(frame, animal, cx, cy, status="measured"):
    row = measured(frame, animal, cx, cy)
    row["x0"], row["y0"], row["x1"], row["y1"] = 1513, 431, 1581, 490
    row["position_status"] = status
    if status != "measured":
        row["visible"] = 0
        row["area"] = 0
    return row


def test_one_frame_step_over_the_limit_is_flagged_and_150_is_not():
    rows = [
        measured(1, 3, 0, 0),
        measured(2, 3, 150, 0),   # exactly the limit: allowed
        measured(3, 3, 302, 0),   # 152 px: flagged
        lost(4, 3),
        measured(6, 3, 900, 0),   # gap, not a one-frame step
    ]
    events = batch.identity_events(rows, 150)
    assert events["3"] == [(3, "step", 152)]


def test_centre_on_another_animals_last_box_is_flagged_across_segments():
    prev = [plant_box(26, 2, 1543, 465)]
    rows = [
        measured(1, 3, 100, 100),
        plant_box(2, 3, 1544, 484),
        reassigned(3, 3, 1544, 460),
    ]
    events = batch.identity_events(rows, 150, prev)
    kinds = [(frame, kind) for frame, kind, _ in events["3"]]
    assert (2, "spot") in kinds
    assert (3, "spot") in kinds
    # Animal 2's own box is not a stolen spot, and reassigned_far stays its own status.
    assert rows[2]["position_status"] == "reassigned_far"
    count, text = batch.format_identity(events["3"], limit=5)
    assert count == 2
    assert "2 (step" in text and "on animal 2" in text
    assert "3 (on animal 2)" in text


def test_rerun_starts_at_the_first_stolen_spot_and_includes_later_segments(tmp_path):
    seg1 = [plant_box(1, 2, 1543, 465), measured(1, 3, 100, 100),
            plant_box(2, 2, 1543, 465), plant_box(2, 3, 1544, 484)]
    seg2 = [measured(1, 2, 10, 10), measured(1, 3, 10, 10)]
    plan = [lay_segment(tmp_path, 1, seg1), lay_segment(tmp_path, 2, seg2)]
    assert batch.first_foreign_index(plan) == 1
    message = batch.rerun_message(plan, 1, 1.2)
    assert "seg_001 through seg_002" in message
    assert "2 segments" in message
    clean = [lay_segment(tmp_path / "clean", 1, [measured(1, 2, 10, 10), measured(1, 3, 400, 400)])]
    assert batch.first_foreign_index(clean) is None
    assert "Nothing needs to be tracked again" in batch.rerun_message(clean, None, 1.2)
    # 200 px onto the plant box is a warning, not a drop, so it does not force a re-run.
    wobble = [plant_box(1, 2, 1543, 465), measured(1, 3, 1344, 484),
              plant_box(2, 2, 1543, 465), plant_box(2, 3, 1544, 484)]
    wobble_plan = [lay_segment(tmp_path / "wobble", 1, wobble)]
    assert batch.identity_events(wobble, 150)["3"]
    assert batch.first_foreign_index(wobble_plan, 400) is None


def test_segment1_stops_only_above_20_percent():
    # Exactly 2 of 10 is 20%. That is the warning line, and it must not stop the run.
    assert batch.segment1_stop_reasons(rows_for(2, {9, 10}), 0.2) == []
    assert batch.block_after_segment1([], False) is False


def test_segment1_stop_names_the_animal_and_why():
    reasons = batch.segment1_stop_reasons(rows_for(3, {2, 3, 4}), 0.2)
    assert len(reasons) == 1
    assert "animal 3" in reasons[0]
    assert "30.0%" in reasons[0]
    assert "3 of 10" in reasons[0]
    assert "more than 20%" in reasons[0]
    message = batch.segment1_stop_message(reasons)
    assert "animal 3" in message
    assert "Segment 2 was not started" in message
    assert "--force" in message
    assert batch.block_after_segment1(reasons, force=False) is True
    assert batch.block_after_segment1(reasons, force=True) is False


def test_segment1_stop_lists_every_animal_over_the_limit():
    rows = rows_for(1, set()) + rows_for(2, {1, 2, 3}) + rows_for(4, {1, 2, 3, 4})
    reasons = batch.segment1_stop_reasons(rows, 0.2)
    assert [reason.split(":")[0] for reason in reasons] == ["animal 2", "animal 4"]
    assert "animal 1" not in " ".join(reasons)


def test_inferred_overlap_does_not_count_as_lost_for_the_stop():
    # 1 lost frame and 9 inferred frames. Only the lost frame counts.
    rows = rows_for(2, {1}, status_for_rest="inferred_overlap")
    assert batch.segment1_stop_reasons(rows, 0.2) == []
    # 3 lost frames still stop, and the inferred frames stay out of the lost count.
    rows = rows_for(2, {1, 2, 3}, status_for_rest="inferred_overlap")
    reasons = batch.segment1_stop_reasons(rows, 0.2)
    assert len(reasons) == 1
    assert "3 of 10" in reasons[0]


def test_manual_seed_does_nothing_when_the_animal_is_already_in_the_mask(tmp_path):
    from PIL import Image
    import numpy as np
    labels = np.zeros((6, 6), dtype=np.uint8)
    labels[0, 0] = 1
    labels[2, 2] = 3
    path = tmp_path / "00120.png"
    Image.fromarray(labels).save(path)
    assert batch.ids_in_mask(path) == {1, 3}
    assert batch.animal_already_seeded({1, 3}, 2) is False
    labels[4, 4] = 2
    Image.fromarray(labels).save(path)
    seeded = batch.ids_in_mask(path)
    assert seeded == {1, 2, 3}
    assert batch.animal_already_seeded(seeded, 2) is True


def test_drop_mode_tracks_are_not_skipped_as_reid(tmp_path):
    rows = [measured(frame, 1, 10, 10) for frame in range(1, 6)]
    item = lay_segment(tmp_path, 1, rows)
    assert batch.segment_is_finished(item)
    assert batch.segment_matches_mode(item, "reid") is False
    (item["work"] / "run_settings.json").write_text(json.dumps({"overlap_mode": "drop"}))
    assert batch.segment_matches_mode(item, "reid") is False
    (item["work"] / "run_settings.json").write_text(json.dumps({"overlap_mode": "reid"}))
    assert batch.segment_matches_mode(item, "reid") is True


def test_pending_message_lists_frame_score_and_box():
    pending = [
        {"frame": 10, "score": 0.65, "box_xyxy": [796.2, 389.4, 902.1, 497.2], "status": "pending"},
        {"frame": 20, "score": 0.7, "box_xyxy": [887, 384, 1040, 484], "status": "pending"},
    ]
    text = batch.pending_terminal_message(pending)
    assert "frame 10, score 0.65, box [796, 389, 902, 497]" in text
    assert "frame 20, score 0.70, box [887, 384, 1040, 484]" in text
    assert "cannot be answered here" in text
    assert "Run the same command in a terminal" in text
