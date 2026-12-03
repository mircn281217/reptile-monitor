"""Run the tortoise video as many 2-minute segments, then stack the results.

Segment 1 is the usual detect and review, so you confirm the animals.
Every segment, including segment 1, uses overlap_mode reid. Later segments
start from the previous segment's last masks and do not ask again.

A segment with a finished tracks.csv from this overlap mode is skipped.
Ctrl+C keeps finished segments. If segment 1 lost an animal on more than the
allowed share of frames, the run stops before segment 2 unless you pass --force.

Seen time and inferred time are never added together. metrics.py does that
counting, and this script does not change it.

Usage:
    python scripts/run_long.py --dry-run
    python scripts/run_long.py --only 1
    python scripts/run_long.py
    python scripts/run_long.py --force
    python scripts/run_long.py --only 3 --manual-seed 2
"""

from __future__ import annotations

import argparse
import csv
import json
import math
import os
import subprocess
import sys
import time
from pathlib import Path

import yaml

REPO = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(REPO / "src"))
from reid import MANUAL_SEED, simulate_drops  # noqa: E402

# Same columns as src/track.py, plus two so a row can be traced to its segment.
# metrics.py reads the original names and ignores the extra ones.
ALL_COLUMNS = [
    "frame", "t_seconds", "animal_id", "cx", "cy", "area",
    "x0", "y0", "x1", "y1", "visible", "position_status",
    "segment", "segment_frame",
]
REPORT_COLUMNS = [
    "segment", "animal_id", "frames",
    "frac_measured", "frac_inferred_overlap", "frac_reassigned_far", "reassigned_rows", "frac_lost",
    "drift_checked", "worst_shift_px", "drifted",
    "id_jump", "jump_px", "identity_frames", "identity_first",
    "pending_candidates", "warning",
]
# How many flagged frames to write out. The count itself is identity_frames.
IDENTITY_SHOW = 5


def segment_name(index: int) -> str:
    return f"seg_{index:03d}"


def segment_spans(duration_s: float, segment_s: float) -> list[tuple[float, float]]:
    """(start_seconds, length_seconds) for each piece. The last piece is kept even if it is short."""
    if duration_s <= 0:
        raise SystemExit("video length must be greater than 0")
    if segment_s <= 0:
        raise SystemExit("segment length must be greater than 0")
    spans = []
    start = 0.0
    while start < duration_s - 1e-3:
        length = min(float(segment_s), duration_s - start)
        if length < 1e-3:
            break
        spans.append((start, length))
        start += float(segment_s)
    return spans


def estimate_frame_count(length_s: float, fps: float) -> int:
    """How many frames ffmpeg's fps filter writes.

    One frame at t = 0, then every 1/fps seconds, while t is still inside the
    clip. A 120 s clip at 1 fps is 120 frames, same as clip 1 and clip 2.
    """
    if length_s <= 0 or fps <= 0:
        return 0
    return max(1, math.floor((length_s - 1e-9) * fps) + 1)


def build_plan(duration_s: float, segment_s: float, fps: float) -> list[dict]:
    plan = []
    for index, (start, length) in enumerate(segment_spans(duration_s, segment_s), start=1):
        plan.append({
            "index": index,
            "name": segment_name(index),
            "start_s": start,
            "length_s": length,
            "frames_est": estimate_frame_count(length, fps),
        })
    return plan


def trim_seconds(value: float) -> str:
    return f"{value:.3f}".rstrip("0").rstrip(".")


def format_duration(seconds: float) -> str:
    seconds = max(0, int(round(seconds)))
    hours, rem = divmod(seconds, 3600)
    minutes, secs = divmod(rem, 60)
    if hours:
        return f"{hours}h {minutes}m"
    if minutes:
        return f"{minutes}m {secs}s"
    return f"{secs}s"


def seconds_left(done_frames: int, done_seconds: float, frames_left: int, fallback_s_per_frame: float) -> float:
    """Time left. Use the measured rate once a segment has been tracked, otherwise the config guess."""
    if frames_left <= 0:
        return 0.0
    if done_frames > 0 and done_seconds > 0:
        return (done_seconds / done_frames) * frames_left
    return fallback_s_per_frame * frames_left


def progress_line(index: int, total: int, elapsed_s: float, left_s: float) -> str:
    return (f"segment {index} of {total}, elapsed {format_duration(elapsed_s)}, "
            f"estimated time left {format_duration(left_s)}")


def format_plan(video, duration_s, segment_s, fps, plan, seconds_per_frame,
                frames_root, out_root, overlap_mode) -> str:
    total_frames = sum(item["frames_est"] for item in plan)
    estimate = total_frames * seconds_per_frame
    lines = [
        f"video: {video}",
        f"duration: {trim_seconds(duration_s)} s ({format_duration(duration_s)})",
        f"segment length: {segment_s:g} s",
        f"frame rate: {fps:g} fps",
        f"segments: {len(plan)}",
    ]
    for item in plan:
        lines.append(
            f"  {item['name']}  start {trim_seconds(item['start_s'])} s  "
            f"length {trim_seconds(item['length_s'])} s  frames ~{item['frames_est']}"
        )
    lines.append(f"frames ~{total_frames}")
    lines.append(f"estimated tracking time: {format_duration(estimate)} ({seconds_per_frame:g} s/frame)")
    lines.append(f"overlap_mode: {overlap_mode} on every segment, including segment 1")
    lines.append("segment 1 still asks you to confirm the animals; later segments do not")
    lines.append(f"frames folders: {frames_root}")
    lines.append(f"results folders: {out_root}")
    return "\n".join(lines)


def carried_animals(animals: dict) -> dict:
    """Same animal IDs, with no prompt on frame 1.

    A frame 1 box or click would send the tracker back to where the animal
    stood at the start of the video. Frame 0 is before this segment, so the
    seed mask is what gets used. Old re-clicks are dropped for the same reason.
    """
    ids = sorted({int(item["animal_id"]) for item in animals.get("prompts", [])})
    if not ids:
        raise SystemExit("No animals to carry. Confirm the animals on segment 1 first.")
    prompts = [
        {"animal_id": animal_id, "frame": 0, "point_xy": [0, 0], "source": "previous_segment"}
        for animal_id in ids
    ]
    return {"prompts": prompts}


def tracks_are_finished(path: Path, n_frames: int) -> bool:
    """True when every animal has a row for every extracted frame.

    A crash while the file is being written leaves a short file, so the
    segment is run again. A finished file is skipped.
    """
    if n_frames <= 0 or not path.is_file() or path.stat().st_size == 0:
        return False
    expected = set(range(1, n_frames + 1))
    try:
        with path.open(newline="") as handle:
            reader = csv.DictReader(handle)
            if not reader.fieldnames or "frame" not in reader.fieldnames or "animal_id" not in reader.fieldnames:
                return False
            seen: dict[str, set[int]] = {}
            for row in reader:
                if not row.get("frame") or row.get("animal_id") in (None, ""):
                    return False
                seen.setdefault(str(row["animal_id"]), set()).add(int(row["frame"]))
    except (csv.Error, ValueError, OSError):
        return False
    if not seen:
        return False
    return all(frames == expected for frames in seen.values())


def same_extract(info: dict, start: float, length: float, fps: float, video: str) -> bool:
    """True when the frames folder was cut with these settings."""
    try:
        return (
            math.isclose(float(info["start_s"]), float(start), rel_tol=0, abs_tol=1e-3)
            and math.isclose(float(info["length_s"]), float(length), rel_tol=0, abs_tol=1e-3)
            and math.isclose(float(info["fps"]), float(fps), rel_tol=0, abs_tol=1e-6)
            and info.get("video") == video
        )
    except (KeyError, TypeError, ValueError):
        return False


def merge_tracks(parts: list[tuple[str, float, list[dict]]], fps: float) -> list[dict]:
    """Stack segment tracks into one clip.

    parts are (segment name, start_seconds, rows). Frame numbers restart at 1
    in every segment, so they are rewritten 1, 2, 3, ... across the video.
    metrics.py sorts by frame. t_seconds is seconds from the start of the video.

    position_status is copied. Measured rows and inferred_overlap rows stay
    separate. This does not add seen time and inferred time together.
    """
    merged = []
    next_frame = 1
    for name, start_s, rows in parts:
        grouped: dict[int, list[dict]] = {}
        for row in rows:
            grouped.setdefault(int(row["frame"]), []).append(row)
        for local in sorted(grouped):
            group = sorted(grouped[local], key=lambda row: int(row["animal_id"]))
            for row in group:
                out = dict(row)
                if str(row.get("t_seconds", "")) == "":
                    local_t = (local - 1) / fps
                else:
                    local_t = float(row["t_seconds"])
                out["segment"] = name
                out["segment_frame"] = local
                out["frame"] = next_frame
                out["t_seconds"] = round(float(start_s) + local_t, 3)
                merged.append(out)
            next_frame += 1
    return merged


def rows_for_animal(rows: list[dict], animal_id) -> list[dict]:
    want = str(animal_id)
    found = [row for row in rows if str(row["animal_id"]) == want]
    found.sort(key=lambda row: int(row["frame"]))
    return found


def centre(row: dict) -> tuple[float, float] | None:
    if row.get("position_status") == "lost":
        return None
    if row.get("cx") in ("", None) or row.get("cy") in ("", None):
        return None
    return float(row["cx"]), float(row["cy"])


def jump_distance(prev_rows: list[dict], next_rows: list[dict], animal_id) -> float | None:
    """Pixels between the last frame of one segment and the first of the next.

    None when either frame has no position, so a loss is not called a jump.
    """
    prev = rows_for_animal(prev_rows, animal_id)
    nxt = rows_for_animal(next_rows, animal_id)
    if not prev or not nxt:
        return None
    a = centre(prev[-1])
    b = centre(nxt[0])
    if a is None or b is None:
        return None
    return math.hypot(b[0] - a[0], b[1] - a[1])


def status_fractions(rows: list[dict], animal_id) -> dict:
    subset = rows_for_animal(rows, animal_id)
    counts = {"measured": 0, "inferred_overlap": 0, "reassigned_far": 0, "lost": 0}
    for row in subset:
        status = row.get("position_status") or ""
        if status not in counts:
            status = "measured" if str(row.get("visible")) == "1" else "lost"
        counts[status] += 1
    n = len(subset)
    if n == 0:
        return {"frames": 0, "frac_measured": 0.0, "frac_inferred_overlap": 0.0,
                "frac_reassigned_far": 0.0, "reassigned_rows": 0, "frac_lost": 0.0}
    return {
        "frames": n,
        "frac_measured": counts["measured"] / n,
        "frac_inferred_overlap": counts["inferred_overlap"] / n,
        "frac_reassigned_far": counts["reassigned_far"] / n,
        "reassigned_rows": counts["reassigned_far"],
        "frac_lost": counts["lost"] / n,
    }


def segment1_stop_reasons(rows: list[dict], lost_limit: float) -> list[str]:
    """Animals in segment 1 lost on more than `lost_limit` of the frames.

    The same cutoff as the per-segment warning. Exactly the limit is allowed.
    inferred_overlap is not counted as lost.
    """
    animals = sorted({str(row["animal_id"]) for row in rows}, key=lambda animal_id: int(animal_id))
    reasons = []
    for animal_id in animals:
        stats = status_fractions(rows, animal_id)
        if stats["frames"] == 0 or stats["frac_lost"] <= lost_limit:
            continue
        lost_n = sum(1 for row in rows_for_animal(rows, animal_id) if row.get("position_status") == "lost")
        reasons.append(
            f"animal {animal_id}: lost {stats['frac_lost']:.1%} of frames "
            f"({lost_n} of {stats['frames']}), more than {lost_limit:.0%}"
        )
    return reasons


def segment1_stop_message(reasons: list[str]) -> str:
    lines = ["Stopped after segment 1. An animal was lost on too many frames."]
    lines.extend(f"  {reason}" for reason in reasons)
    lines.append("Segment 2 was not started. Pass --force to continue anyway.")
    return "\n".join(lines)


def block_after_segment1(reasons: list[str], force: bool) -> bool:
    """True when the run must stop before segment 2."""
    return bool(reasons) and not force


def far_reassigned_ids(prev_rows: list[dict] | None, rows: list[dict], near_px: float) -> list[str]:
    """IDs whose reassigned_far position is farther than near_px from the last measurement.

    The last measurement may be in the previous segment. A far guess does not
    become the new last measurement.
    """
    animals = sorted({str(row["animal_id"]) for row in rows}, key=lambda animal_id: int(animal_id))
    found = []
    for animal_id in animals:
        sequence = []
        if prev_rows:
            sequence.extend(rows_for_animal(prev_rows, animal_id))
        sequence.extend(rows_for_animal(rows, animal_id))
        last = None
        far = False
        for row in sequence:
            status = row.get("position_status")
            if status == "measured":
                point = centre(row)
                if point is not None:
                    last = point
            elif status == "reassigned_far" and last is not None:
                point = centre(row)
                if point is not None and math.hypot(point[0] - last[0], point[1] - last[1]) > near_px:
                    far = True
        if far:
            found.append(animal_id)
    return found


def swap_pair_notes(pairs: list[tuple[int, int]]) -> list[str]:
    notes = []
    seen = set()
    for animal_a, animal_b in sorted(pairs):
        text = (f"animal {animal_a} and animal {animal_b} were both far from where they were last seen, "
                f"so this pair could have swapped")
        if text not in seen:
            seen.add(text)
            notes.append(text)
    return notes


def recorded_swap_pairs(work: Path) -> list[tuple[int, int]]:
    """Pairs written by track.py when two held or lost IDs were both far on one frame."""
    path = work / "reid_flags.json"
    if not path.is_file():
        return []
    try:
        data = json.loads(path.read_text())
    except json.JSONDecodeError:
        return []
    pairs = []
    for pair in data.get("swap_pairs", []):
        if len(pair) != 2:
            continue
        animal_a, animal_b = sorted(int(value) for value in pair)
        pairs.append((animal_a, animal_b))
    return pairs


def reassigned_summary(rows: list[dict]) -> dict:
    """Count reassigned_far rows. These are not measured sightings."""
    by_animal: dict[str, int] = {}
    for row in rows:
        if row.get("position_status") != "reassigned_far":
            continue
        key = str(row["animal_id"])
        by_animal[key] = by_animal.get(key, 0) + 1
    return {
        "rows": sum(by_animal.values()),
        "by_animal": by_animal,
        "note": "position_status reassigned_far. Not a measured sighting. "
                "Not included in seconds_by_state, seconds_by_zone, or frames_visible.",
    }


def write_reassigned_summary(summary_path: Path, tracks_path: Path) -> dict:
    """Add the reassigned_far count onto a summary.json that metrics.py already wrote.

    Does not change the seconds or frames_visible that metrics.py calculated.
    """
    if not summary_path.is_file() or not tracks_path.is_file():
        return {}
    data = json.loads(summary_path.read_text())
    counts = reassigned_summary(read_csv(tracks_path))
    data["reassigned_far"] = counts
    summary_path.write_text(json.dumps(data, indent=2) + "\n")
    return counts


def _box(row: dict) -> list[float] | None:
    if row.get("x0") in ("", None):
        return None
    try:
        return [float(row[key]) for key in ("x0", "y0", "x1", "y1")]
    except (TypeError, ValueError):
        return None


def _inside(point: tuple[float, float], box: list[float]) -> bool:
    return box[0] <= point[0] <= box[2] and box[1] <= point[1] <= box[3]


def identity_events(rows: list[dict], max_step_px: float,
                    prev_rows: list[dict] | None = None) -> dict[str, list[tuple]]:
    """Frames inside this segment that look like a swapped ID.

    Two kinds, both kept:
    - step: this frame and the previous frame are one apart, both have a centre,
      and the centre moved more than max_step_px. A gap is not a one-frame step.
      The cut between segments is not included; that is the separate ID-jump check.
    - spot: a measured or reassigned_far centre sits inside another animal's last
      measured box. That box may come from the previous segment. reassigned_far
      does not become the new last measured box.

    Returns animal_id -> [(frame, kind, detail), ...] in frame order.
    """
    animals = sorted({str(row["animal_id"]) for row in rows}, key=lambda animal_id: int(animal_id))
    last_box: dict[str, list[float]] = {}
    if prev_rows:
        for row in sorted(prev_rows, key=lambda item: int(item["frame"])):
            if row.get("position_status") != "measured":
                continue
            box = _box(row)
            if box is not None:
                last_box[str(row["animal_id"])] = box
    at: dict[int, dict[str, dict]] = {}
    for row in rows:
        at.setdefault(int(row["frame"]), {})[str(row["animal_id"])] = row
    events = {animal_id: [] for animal_id in animals}
    previous: dict[str, tuple[int, tuple[float, float]] | None] = {animal_id: None for animal_id in animals}
    for frame in sorted(at):
        for animal_id in animals:
            row = at[frame].get(animal_id)
            if row is None:
                continue
            point = centre(row)
            prior = previous[animal_id]
            if point is not None and prior is not None and frame == prior[0] + 1:
                distance = math.hypot(point[0] - prior[1][0], point[1] - prior[1][1])
                if distance > max_step_px:
                    events[animal_id].append((frame, "step", distance))
            if point is not None:
                previous[animal_id] = (frame, point)
            elif row.get("position_status") == "lost":
                previous[animal_id] = None
            if point is not None and row.get("position_status") in ("measured", "reassigned_far"):
                for other, box in last_box.items():
                    if other != animal_id and _inside(point, box):
                        events[animal_id].append((frame, "spot", other))
                        break
            if row.get("position_status") == "measured":
                box = _box(row)
                if box is not None:
                    last_box[animal_id] = box
    return events


def format_identity(events: list[tuple], limit: int = IDENTITY_SHOW) -> tuple[int, str]:
    """(frame count, first few frames). A frame with two reasons is counted once."""
    by_frame: dict[int, list[tuple]] = {}
    for frame, kind, detail in events:
        by_frame.setdefault(int(frame), []).append((kind, detail))
    frames = sorted(by_frame)
    parts = []
    for frame in frames[:limit]:
        bits = []
        for kind, detail in by_frame[frame]:
            if kind == "step":
                bits.append(f"step {float(detail):.0f}px")
            else:
                bits.append(f"on animal {detail}")
        parts.append(f"{frame} ({', '.join(bits)})")
    if len(frames) > limit:
        parts.append(f"+{len(frames) - limit} more")
    return len(frames), "; ".join(parts)


def segment_drops(rows: list[dict], prev_rows: list[dict] | None, drop_step_px: float) -> list[dict]:
    """Drops inside this segment. The previous segment's last frame counts as frame 0.

    Segment frame numbers start at 1, so frame 0 is the carried predecessor and
    is not itself a drop in this segment. drop_step_px is the drop limit, not
    the 150 px identity warning.
    """
    prefix = []
    if prev_rows:
        last = max(int(row["frame"]) for row in prev_rows)
        for row in prev_rows:
            if int(row["frame"]) != last:
                continue
            carried = dict(row)
            carried["frame"] = 0
            prefix.append(carried)
    found = simulate_drops(prefix + list(rows), drop_step_px)
    return [item for item in found if int(item["frame"]) != 0]


def has_foreign_spot(rows: list[dict], prev_rows: list[dict] | None, drop_step_px: float = 400) -> bool:
    """True when this segment has a jump over drop_step_px onto another animal's last box."""
    return bool(segment_drops(rows, prev_rows, drop_step_px))


def first_foreign_index(plan: list[dict], drop_step_px: float = 400) -> int | None:
    """Earliest finished segment with a jump over drop_step_px onto another last box.

    Later segments have to be tracked again too: each one is seeded from the
    previous segment's mask. The 150 px identity warning does not count.
    """
    finished: dict[int, list[dict]] = {}
    for item in plan:
        if segment_is_finished(item):
            finished[item["index"]] = read_csv(item["work"] / "tracks.csv")
    for item in plan:
        rows = finished.get(item["index"])
        if rows is None:
            continue
        prev = None if item["index"] == 1 else finished.get(item["index"] - 1)
        if has_foreign_spot(rows, prev, drop_step_px):
            return item["index"]
    return None


def segments_to_rerun(plan: list[dict], first: int | None) -> list[dict]:
    """Finished segments from `first` onward. Empty when nothing was stolen."""
    if first is None:
        return []
    return [item for item in plan if item["index"] >= first and segment_is_finished(item)]


def segment_is_current(item: dict, overlap_mode: str, first_bad: int | None) -> bool:
    """Finished tracks from this overlap mode, and not seeded from a stolen spot."""
    if not segment_matches_mode(item, overlap_mode):
        return False
    return first_bad is None or item["index"] < first_bad


def identity_lines(plan: list[dict], max_step_px: float) -> list[str]:
    """One line per animal that has an inside-segment flag. For the dry run."""
    finished: dict[int, list[dict]] = {}
    for item in plan:
        if segment_is_finished(item):
            finished[item["index"]] = read_csv(item["work"] / "tracks.csv")
    lines = []
    for item in plan:
        rows = finished.get(item["index"])
        if rows is None:
            continue
        prev = None if item["index"] == 1 else finished.get(item["index"] - 1)
        events = identity_events(rows, max_step_px, prev)
        for animal_id in sorted(events, key=lambda animal_id: int(animal_id)):
            count, text = format_identity(events[animal_id])
            if count:
                lines.append(f"{item['name']} animal {animal_id}: {count} identity frames: {text}")
    return lines


def rerun_message(plan: list[dict], first: int | None, seconds_per_frame: float,
                  drop_step_px: float = 400) -> str:
    """Which finished segments the spot fix has to track again, and how long."""
    chosen = segments_to_rerun(plan, first)
    if not chosen:
        return ("No segment has a sudden jump onto another animal's last measured box. "
                "Nothing needs to be tracked again for that.")
    frames = 0
    for item in chosen:
        count = jpg_count(item["frames_dir"])
        frames += count if count else int(item.get("frames_est", 0))
    return (
        f"Re-run {chosen[0]['name']} through {chosen[-1]['name']} "
        f"({len(chosen)} segments). A measured centre jumps more than {drop_step_px:g} px "
        f"onto another animal's last measured box in {plan[first - 1]['name']}, and each later "
        f"segment is seeded "
        f"from the previous mask. {frames} frames, about "
        f"{format_duration(frames * seconds_per_frame)} at {seconds_per_frame:g} s/frame."
    )


def _in_polygon(x: float, y: float, polygon: list) -> bool:
    inside = False
    j = len(polygon) - 1
    for i, point in enumerate(polygon):
        xi, yi = point
        xj, yj = polygon[j]
        if (yi > y) != (yj > y):
            denom = (yj - yi) or 1e-12
            if x < (xj - xi) * (y - yi) / denom + xi:
                inside = not inside
        j = i
    return inside


def drop_simulation_lines(plan: list[dict], drop_step_px: float, zones_path: Path) -> list[str]:
    """Per segment and animal, how many existing measured frames the drop rule removes.

    Uses all_tracks.csv when the long run has already stacked one. Counts how
    many of those centres sit in the lamp_right zone. Does not change any file.
    """
    all_path = plan[0]["work"].parent / "all_tracks.csv" if plan else None
    if all_path is None or not all_path.is_file():
        return ["No all_tracks.csv, so the drop simulation was not run."]
    lamp = []
    if zones_path.is_file():
        lamp = json.loads(zones_path.read_text()).get("lamp_right") or []
    counts: dict[tuple, list[int]] = {}
    for item in simulate_drops(read_csv(all_path), drop_step_px):
        key = (item.get("segment") or "?", int(item["animal_id"]))
        bucket = counts.setdefault(key, [0, 0])
        bucket[0] += 1
        if lamp and _in_polygon(float(item["cx"]), float(item["cy"]), lamp):
            bucket[1] += 1
    lines = ["drop simulation: segment animal dropped in_lamp_right"]
    if not counts:
        lines.append("drop simulation: no frame meets all three conditions")
        return lines
    for segment, animal_id in sorted(counts):
        dropped, in_lamp = counts[(segment, animal_id)]
        lines.append(f"{segment} animal {animal_id}: {dropped} dropped, {in_lamp} in lamp_right")
    lines.append(
        f"drop simulation total: {sum(v[0] for v in counts.values())} dropped, "
        f"{sum(v[1] for v in counts.values())} in lamp_right"
    )
    return lines


def quality_notes(segment: str, animal_id, frac_lost: float, lost_limit: float,
                  jumped: bool, distance: float | None, jump_limit: float) -> list[str]:
    notes = []
    if frac_lost > lost_limit:
        notes.append(
            f"{segment} animal {animal_id}: lost {frac_lost:.1%} of frames (more than {lost_limit:.0%})"
        )
    if jumped:
        notes.append(
            f"{segment} animal {animal_id}: ID jump of {distance:.0f} px "
            f"from the previous segment (more than {jump_limit:g} px)"
        )
    return notes


# ------------------------------------------------------------------- files


def read_csv(path: Path) -> list[dict]:
    with path.open(newline="") as handle:
        return list(csv.DictReader(handle))


def write_csv(path: Path, rows: list[dict], fieldnames: list[str]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("w", newline="") as handle:
        writer = csv.DictWriter(handle, fieldnames=fieldnames, extrasaction="ignore")
        writer.writeheader()
        writer.writerows(rows)


def jpg_count(folder: Path) -> int:
    if not folder.is_dir():
        return 0
    return sum(1 for path in folder.glob("*.jpg") if path.is_file())


def segment_is_finished(item: dict) -> bool:
    return tracks_are_finished(item["work"] / "tracks.csv", jpg_count(item["frames_dir"]))


def recorded_overlap(work: Path) -> str | None:
    """Overlap mode written after a successful track. Missing means the tracks are from an older rule."""
    marker = work / "run_settings.json"
    if not marker.is_file():
        return None
    try:
        mode = json.loads(marker.read_text()).get("overlap_mode")
    except json.JSONDecodeError:
        return None
    return str(mode) if mode else None


def segment_matches_mode(item: dict, overlap_mode: str) -> bool:
    """Finished tracks that were made with this overlap mode. Safe to skip."""
    return segment_is_finished(item) and recorded_overlap(item["work"]) == overlap_mode


# Written into every v2 segment and into out/long/RUN.txt.
# v1 run_settings.json has overlap_mode only, so the two runs stay apart.
DROP_RULE = "drop_step_400"
RUN_LABEL = "v2"


def write_run_settings(work: Path, overlap_mode: str) -> None:
    (work / "run_settings.json").write_text(json.dumps({
        "overlap_mode": overlap_mode,
        "label": RUN_LABEL,
        "drop_rule": DROP_RULE,
    }) + "\n")


def write_run_note(out_root: Path) -> None:
    """A file at the results root so this run is not mistaken for the earlier one."""
    out_root.mkdir(parents=True, exist_ok=True)
    (out_root / "RUN.txt").write_text(
        f"label: {RUN_LABEL}\n"
        f"drop_rule: {DROP_RULE}\n"
        "Warning limit max_step_px is 150. A measured position is dropped only when "
        "the previous frame was measured, the step is over drop_step_px (400), and "
        "the centre lands inside another animal's last measured box.\n"
    )


def video_duration_s(path: Path) -> float:
    try:
        out = subprocess.check_output(
            ["ffprobe", "-v", "error", "-show_entries", "format=duration", "-of", "csv=p=0", str(path)],
            text=True,
        ).strip()
        return float(out)
    except (subprocess.CalledProcessError, ValueError) as exc:
        raise SystemExit(f"Could not read the length of {path}: {exc}") from exc


def species_fps(cfg: dict) -> float:
    # Same rule as src/detect.py load_config.
    species = cfg.get("species")
    table = cfg.get("species_fps") or {}
    if species in table:
        return float(table[species])
    return float(cfg["default_fps"])


def resolve_path(repo: Path, value: str) -> Path:
    path = Path(os.path.expanduser(str(value)))
    if not path.is_absolute():
        path = repo / path
    return path


def load_settings(path: Path) -> dict:
    with path.open() as handle:
        cfg = yaml.safe_load(handle)
    if not isinstance(cfg, dict) or "long" not in cfg:
        raise SystemExit(f"{path} needs a long: block. See config.yaml.")
    return cfg


def write_segment_config(base: dict, repo: Path, dest: Path, frames_dir: Path, work_dir: Path,
                         overlap_mode: str | None) -> Path:
    """A config for one segment. Paths are absolute so the file can live under out/."""
    cfg = json.loads(json.dumps(base))  # plain copy, no yaml tricks
    long_cfg = cfg.get("long", {})
    drop_limit = long_cfg.get("drop_step_px")
    cfg.pop("long", None)
    if drop_limit is not None:
        cfg["tracking"]["drop_step_px"] = drop_limit
    cfg["frames_dir"] = str(frames_dir.resolve())
    cfg["detections_path"] = str((work_dir / "detections.json").resolve())
    cfg["overlays_dir"] = str((work_dir / "detect_overlays").resolve())
    tracking = cfg["tracking"]
    checkpoint = resolve_path(repo, tracking["sam2_checkpoint"])
    tracking["sam2_checkpoint"] = str(checkpoint)
    tracking["review_dir"] = str((work_dir / "review").resolve())
    tracking["tracks_path"] = str((work_dir / "tracks.csv").resolve())
    tracking["masks_dir"] = str((work_dir / "masks").resolve())
    tracking["track_overlays_dir"] = str((work_dir / "track_overlays").resolve())
    if overlap_mode:
        tracking["overlap_mode"] = overlap_mode
    dest.parent.mkdir(parents=True, exist_ok=True)
    dest.write_text("# Generated for one segment by scripts/run_long.py.\n" + yaml.safe_dump(cfg, sort_keys=False))
    return dest


def run_step(argv: list[str], cwd: Path) -> None:
    print("+ " + " ".join(argv), flush=True)
    try:
        subprocess.run(argv, cwd=cwd, check=True)
    except subprocess.CalledProcessError as exc:
        raise SystemExit(f"Command failed ({exc.returncode}): {' '.join(argv)}") from exc


def extract_segment(video: Path, start: float, length: float, fps: float, dest: Path) -> int:
    """Cut one segment and pull frames at `fps`. Skip the cut if it is already done."""
    dest.mkdir(parents=True, exist_ok=True)
    marker = dest / "extract.json"
    info = {"start_s": start, "length_s": length, "fps": fps, "video": str(video)}
    if marker.exists():
        try:
            old = json.loads(marker.read_text())
        except json.JSONDecodeError:
            old = {}
        if same_extract(old, start, length, fps, str(video)) and jpg_count(dest):
            n = jpg_count(dest)
            print(f"frames already extracted: {dest} ({n} frames)", flush=True)
            return n
    for old in dest.glob("*.jpg"):
        old.unlink()
    # Same flags as scripts/extract_frames.sh. -ss before -i, then re-encode, so the cut is exact.
    cmd = [
        "ffmpeg", "-y", "-hide_banner", "-loglevel", "error",
        "-ss", f"{start:.3f}", "-i", str(video),
        "-t", f"{length:.3f}", "-vf", f"fps={fps:g}", "-q:v", "2",
        str(dest / "%05d.jpg"),
    ]
    run_step(cmd, REPO)
    marker.write_text(json.dumps(info) + "\n")
    n = jpg_count(dest)
    if n == 0:
        raise SystemExit(f"ffmpeg wrote no frames to {dest}")
    print(f"wrote {n} frames to {dest}", flush=True)
    return n


def load_candidates_file(work: Path) -> list[dict]:
    path = work / "review" / "candidates.json"
    if not path.exists():
        return []
    try:
        data = json.loads(path.read_text())
    except json.JSONDecodeError:
        return []
    return list(data.get("candidates", []))


def pending_items(work: Path) -> list[dict]:
    return [item for item in load_candidates_file(work) if item.get("status") == "pending"]


def pending_count(work: Path) -> int:
    return len(pending_items(work))


def pending_line(candidate: dict) -> str:
    box = [round(float(value)) for value in candidate["box_xyxy"]]
    return f"frame {candidate['frame']}, score {float(candidate['score']):.2f}, box {box}"


def pending_terminal_message(pending: list[dict]) -> str:
    """Shown when a non-interactive run would otherwise leave boxes pending."""
    lines = ["This terminal is not interactive, so these detector boxes cannot be answered here:"]
    lines.extend(f"  {pending_line(candidate)}" for candidate in pending)
    lines.append("Run the same command in a terminal so you can accept or reject each box.")
    return "\n".join(lines)


def drop_pending(work: Path) -> None:
    """Forget pending boxes so the next track can ask about them again. Rejections stay."""
    path = work / "review" / "candidates.json"
    if not path.exists():
        return
    try:
        data = json.loads(path.read_text())
    except json.JSONDecodeError:
        return
    data["candidates"] = [item for item in data.get("candidates", []) if item.get("status") != "pending"]
    path.write_text(json.dumps(data, indent=2) + "\n")


def drift_of(work: Path) -> dict:
    path = work / "summary.json"
    empty = {"checked": False, "worst_shift_px": "", "drifted": ""}
    if not path.exists():
        return empty
    try:
        data = json.loads(path.read_text())
    except json.JSONDecodeError:
        return empty
    drift = data.get("drift") or {}
    if not drift.get("checked"):
        return empty
    return {
        "checked": True,
        "worst_shift_px": drift.get("worst_shift_px", ""),
        "drifted": drift.get("drifted", ""),
    }


def build_report(plan: list[dict], jump_limit: float, lost_limit: float,
                 near_px: float = 150, max_step_px: float = 150) -> tuple[list[dict], list[str]]:
    """One row per animal per finished segment. Nothing in the tracks is changed."""
    finished: dict[int, list[dict]] = {}
    for item in plan:
        if segment_is_finished(item):
            finished[item["index"]] = read_csv(item["work"] / "tracks.csv")
    table = []
    warnings = []
    for item in plan:
        rows = finished.get(item["index"])
        if rows is None:
            continue
        missing_prev = item["index"] > 1 and (item["index"] - 1) not in finished
        prev = None if item["index"] == 1 or missing_prev else finished[item["index"] - 1]
        animals = sorted({str(row["animal_id"]) for row in rows}, key=int)
        drift = drift_of(item["work"])
        pending = pending_count(item["work"])
        far_ids = {int(animal_id) for animal_id in far_reassigned_ids(prev, rows, near_px)}
        pairs = set(recorded_swap_pairs(item["work"]))
        far_list = sorted(far_ids)
        for i, animal_a in enumerate(far_list):
            for animal_b in far_list[i + 1:]:
                pairs.add((animal_a, animal_b))
        pair_notes = swap_pair_notes(list(pairs))
        warnings.extend(f"{item['name']}: {note}" for note in pair_notes)
        events = identity_events(rows, max_step_px, prev)
        for animal_id in animals:
            stats = status_fractions(rows, animal_id)
            identity_n, identity_text = format_identity(events.get(animal_id, []))
            distance = None
            if item["index"] == 1:
                flag = ""
            elif missing_prev or prev is None:
                flag = "unchecked"
            else:
                distance = jump_distance(prev, rows, animal_id)
                if distance is None:
                    flag = "unchecked"
                elif distance > jump_limit:
                    flag = "yes"
                else:
                    flag = "no"
            # Printed warnings: lost time, an ID jump, and boxes left pending.
            # A cut with no position is written in the csv and is not called a jump.
            printed = quality_notes(
                item["name"], animal_id, stats["frac_lost"], lost_limit,
                flag == "yes", distance, jump_limit,
            )
            csv_notes = list(printed)
            if missing_prev:
                csv_notes.append(f"{item['name']} animal {animal_id}: previous segment is not finished, "
                                 "so the ID jump was not checked")
            elif flag == "unchecked" and item["index"] > 1:
                csv_notes.append(f"{item['name']} animal {animal_id}: no position on one side of the cut, "
                                 "so the ID jump was not checked")
            if identity_n:
                identity_note = (f"{item['name']} animal {animal_id}: {identity_n} identity frames: "
                                 f"{identity_text}")
                printed.append(identity_note)
                csv_notes.append(identity_note)
            if pending and animal_id == animals[0]:
                pending_note = (f"{item['name']}: {pending} detector boxes were left pending. "
                                "No new animal ID was added.")
                printed.append(pending_note)
                csv_notes.append(pending_note)
            for animal_a, animal_b in sorted(pairs):
                if int(animal_id) in (animal_a, animal_b):
                    csv_notes.append(
                        f"animal {animal_a} and animal {animal_b} were both far from where they were "
                        f"last seen, so this pair could have swapped"
                    )
            warnings.extend(printed)
            table.append({
                "segment": item["name"],
                "animal_id": animal_id,
                "frames": stats["frames"],
                "frac_measured": round(stats["frac_measured"], 4),
                "frac_inferred_overlap": round(stats["frac_inferred_overlap"], 4),
                "frac_reassigned_far": round(stats["frac_reassigned_far"], 4),
                "reassigned_rows": stats["reassigned_rows"],
                "frac_lost": round(stats["frac_lost"], 4),
                "drift_checked": drift["checked"],
                "worst_shift_px": drift["worst_shift_px"],
                "drifted": drift["drifted"],
                "id_jump": flag,
                "jump_px": "" if distance is None else round(distance, 1),
                "identity_frames": identity_n,
                "identity_first": identity_text,
                "pending_candidates": pending,
                "warning": " | ".join(csv_notes),
            })
    return table, warnings


def link_frames(plan: list[dict], dest: Path) -> int:
    """Symlinks in video order, named 00001.jpg, 00002.jpg, ... for metrics.py."""
    dest.mkdir(parents=True, exist_ok=True)
    for old in dest.iterdir():
        old.unlink()
    number = 1
    for item in plan:
        frames = sorted(item["frames_dir"].glob("*.jpg"), key=lambda path: int(path.stem))
        for frame in frames:
            (dest / f"{number:05d}.jpg").symlink_to(frame.resolve())
            number += 1
    return number - 1


def write_report(plan: list[dict], dest: Path, jump_limit: float, lost_limit: float,
                 near_px: float = 150, max_step_px: float = 150) -> list[str]:
    table, warnings = build_report(plan, jump_limit, lost_limit, near_px, max_step_px)
    if not table:
        print("no segment report yet (no finished tracks.csv)", flush=True)
        return []
    write_csv(dest, table, REPORT_COLUMNS)
    print(f"wrote {dest}", flush=True)
    totals: dict[str, int] = {}
    for row in table:
        totals[row["segment"]] = totals.get(row["segment"], 0) + int(row["reassigned_rows"])
    for name, total in totals.items():
        print(f"{name}: {total} reassigned_far rows", flush=True)
    if warnings:
        for note in warnings:
            print(f"WARNING {note}", flush=True)
    else:
        print("no warnings for lost time or ID jumps", flush=True)
    return warnings


def combine(plan: list[dict], out_root: Path, zones: Path, fps: float) -> None:
    """Stack tracks, then let metrics.py count the whole video.

    metrics.py keeps seen zone time and inferred zone time apart. This function
    does not add those numbers together.
    """
    parts = []
    for item in plan:
        parts.append((item["name"], item["start_s"], read_csv(item["work"] / "tracks.csv")))
    merged = merge_tracks(parts, fps)
    dest = out_root / "all_tracks.csv"
    write_csv(dest, merged, ALL_COLUMNS)
    n_frames = len({int(row["frame"]) for row in merged})
    print(f"wrote {dest} ({n_frames} frames, time runs from the start of the video)", flush=True)
    frame_dir = out_root / "all_frames"
    linked = link_frames(plan, frame_dir)
    print(f"linked {linked} frames to {frame_dir} for the heat maps and the drift check", flush=True)
    run_step([
        sys.executable, "-u", "src/metrics.py",
        "--tracks", str(dest),
        "--zones", str(zones),
        "--out-dir", str(out_root),
        "--frames", str(frame_dir),
        "--fps", str(fps),
    ], REPO)
    print("Seen time and inferred time are separate in summary.json. They were not added together.", flush=True)
    counts = write_reassigned_summary(out_root / "summary.json", dest)
    if counts:
        print(f"reassigned_far rows in the whole file: {counts['rows']} {counts['by_animal']}", flush=True)
    for path in sorted((out_root / "heatmaps").glob("animal_*.png")):
        print(f"heat map: {path}", flush=True)


# ------------------------------------------------------------------- one segment


def ids_in_mask(path: Path) -> set[int]:
    """Animal IDs with at least one pixel in a saved mask."""
    import numpy as np
    from PIL import Image
    labels = np.array(Image.open(path))
    return {int(value) for value in np.unique(labels) if int(value)}


def last_seed_mask(work: Path) -> Path:
    tracks = work / "tracks.csv"
    if not tracks.is_file():
        raise SystemExit(f"--manual-seed needs tracks in {work}.")
    last = max(int(row["frame"]) for row in read_csv(tracks))
    path = work / "masks" / f"{last:05d}.png"
    if not path.is_file():
        raise SystemExit(f"--manual-seed needs the last mask {path}.")
    return path


def animal_already_seeded(seeded_ids: set[int], animal_id: int) -> bool:
    """True when this animal already has pixels in the previous segment's mask."""
    return animal_id in seeded_ids


def print_animal_mask_report(tracks_path: Path, animal_id: int, overlay_dir: Path) -> None:
    """Mask area on every frame, then how many frames fell in each status."""
    rows = [row for row in read_csv(tracks_path) if int(row["animal_id"]) == animal_id]
    counts = {"measured": 0, "inferred_overlap": 0, "reassigned_far": 0, "lost": 0}
    print(f"animal {animal_id} mask area by frame:", flush=True)
    for row in rows:
        status = row["position_status"]
        counts[status] = counts.get(status, 0) + 1
        area = row["area"] if row["area"] not in ("", None) else 0
        print(f"  frame {int(row['frame']):3d}  area {area}  {status}", flush=True)
    print(
        f"animal {animal_id}: measured {counts['measured']}, "
        f"inferred_overlap {counts['inferred_overlap']}, "
        f"reassigned_far {counts['reassigned_far']}, lost {counts['lost']}",
        flush=True,
    )
    for frame in (1, 40, 80, 120):
        path = overlay_dir / f"{frame:05d}.jpg"
        if path.is_file():
            print(f"overlay frame {frame}: {path}", flush=True)


def prepare_animals(item: dict, plan: list[dict], out_root: Path) -> None:
    """Segment 1: the confirmed file. Later segments: the same IDs, no old clicks."""
    animals_path = item["work"] / "review" / "animals.json"
    if item["index"] == 1:
        if animals_path.exists():
            snapshot = out_root / "starting_animals.json"
            snapshot.parent.mkdir(parents=True, exist_ok=True)
            snapshot.write_text(animals_path.read_text())
            print(f"starting animals: {snapshot}", flush=True)
        return
    source = plan[0]["work"] / "review" / "animals.json"
    if not source.exists():
        raise SystemExit(f"{item['name']} needs the animals confirmed on segment 1 ({source}).")
    if not segment_is_finished(plan[item["index"] - 2]):
        prev = plan[item["index"] - 2]
        raise SystemExit(f"{item['name']} needs finished tracks in {prev['work']} so the IDs can continue.")
    animals = json.loads(source.read_text())
    carried = carried_animals(animals)
    animals_path.parent.mkdir(parents=True, exist_ok=True)
    animals_path.write_text(json.dumps(carried, indent=2) + "\n")
    ids = [prompt["animal_id"] for prompt in carried["prompts"]]
    print(f"carrying animal IDs {ids} from {plan[0]['name']}", flush=True)


def run_segment(item: dict, plan: list[dict], base_cfg: dict, repo: Path, video: Path, fps: float,
                zones: Path, out_root: Path, overlap_mode: str, first_bad: int | None = None,
                manual_seed: int | None = None) -> float:
    """Run one segment. Returns seconds spent in track.py, or 0 if tracking was skipped."""
    ask_for_click = False
    if manual_seed is not None:
        if item["index"] == 1:
            raise SystemExit("--manual-seed is for a later segment. Segment 1 already asks you to confirm the animals.")
        seeded = ids_in_mask(last_seed_mask(plan[item["index"] - 2]["work"]))
        if animal_already_seeded(seeded, manual_seed):
            print(f"{item['name']}: animal {manual_seed} is already in the seed mask. Not asking for a click.",
                  flush=True)
        else:
            ask_for_click = True
            print(f"{item['name']}: animal {manual_seed} has no mask in {plan[item['index'] - 2]['name']}. "
                  "The other animals keep that mask. This click is the only new seed.",
                  flush=True)
    if item["index"] > 1 and not segment_is_current(plan[item["index"] - 2], overlap_mode, first_bad):
        prev = plan[item["index"] - 2]
        if segment_matches_mode(prev, overlap_mode):
            raise SystemExit(
                f"{item['name']} needs {prev['name']} tracked again. An animal's centre sat "
                f"inside another animal's last measured box in segment {first_bad}, and later "
                f"segments are seeded from that mask. Run segment {first_bad} first."
            )
        raise SystemExit(
            f"{item['name']} needs finished tracks in {prev['work']} made with overlap_mode "
            f"{overlap_mode}, so animal IDs can continue. Run segment {prev['index']} first."
        )
    n_est = item["frames_est"]
    n = extract_segment(video, item["start_s"], item["length_s"], fps, item["frames_dir"])
    if n != n_est:
        print(f"ffmpeg wrote {n} frames (estimate was {n_est})", flush=True)
    tracked_s = 0.0
    did_track = False
    if segment_is_current(item, overlap_mode, first_bad) and not ask_for_click:
        print(f"{item['name']}: finished tracks.csv already there, skipping track", flush=True)
        if item["index"] == 1:
            prepare_animals(item, plan, out_root)
    else:
        if ask_for_click:
            print(f"{item['name']}: tracking again from your click for animal {manual_seed}.", flush=True)
        elif segment_is_finished(item) and segment_matches_mode(item, overlap_mode):
            print(f"{item['name']}: an animal sat on another's last measured box, "
                  "so this segment will be tracked again", flush=True)
        elif segment_is_finished(item):
            print(f"{item['name']}: tracks were not made with overlap_mode {overlap_mode}, "
                  "so this segment will be tracked again", flush=True)
        # A non-interactive terminal cannot accept or reject boxes. Stop before tracking
        # if boxes are already waiting, and do not leave them pending.
        waiting = pending_items(item["work"])
        if waiting and not sys.stdin.isatty():
            raise SystemExit(pending_terminal_message(waiting))
        if sys.stdin.isatty():
            drop_pending(item["work"])
        config_path = write_segment_config(base_cfg, repo, item["work"] / "config.yaml",
                                           item["frames_dir"], item["work"], overlap_mode)
        prepare_animals(item, plan, out_root)
        animals_path = item["work"] / "review" / "animals.json"
        if ask_for_click:
            print(f"Click animal {manual_seed} on the first frame. "
                  "Left-click the head and the shell. Right-click undoes. Close the window to save.",
                  flush=True)
            run_step([
                sys.executable, "-u", "src/review.py", "--config", str(config_path),
                "--work-dir", str(item["work"]), "click", "--animal", str(manual_seed),
            ], repo)
            saved = json.loads(animals_path.read_text())
            clicks = [prompt for prompt in saved["prompts"]
                      if int(prompt["animal_id"]) == manual_seed and prompt.get("source") == MANUAL_SEED]
            if not clicks:
                raise SystemExit(f"No click was saved for animal {manual_seed}.")
        if item["index"] == 1 and not animals_path.exists():
            run_step([sys.executable, "-u", "src/detect.py", "--config", str(config_path)], repo)
            print("Confirm the animals in the window, then close it. This is the only segment that asks.",
                  flush=True)
            print("Click a box to drop it. Click a missed animal to add it. Right-click undoes the last add.",
                  flush=True)
            run_step([
                sys.executable, "-u", "src/review.py", "--config", str(config_path),
                "--work-dir", str(item["work"]), "first-frame",
            ], repo)
            if not animals_path.exists():
                raise SystemExit(f"No animals saved to {animals_path}.")
            snapshot = out_root / "starting_animals.json"
            snapshot.parent.mkdir(parents=True, exist_ok=True)
            snapshot.write_text(animals_path.read_text())
            print(f"starting animals: {snapshot}", flush=True)
        track_cmd = [
            sys.executable, "-u", "src/track.py",
            "--config", str(config_path),
            "--work-dir", str(item["work"]),
        ]
        if item["index"] > 1:
            track_cmd += ["--seed-from", str(plan[item["index"] - 2]["work"]), "--no-prompt"]
        elif animals_path.exists():
            # The review, including the frame-10 box given to ID 3, is already saved.
            # Do not open the click window and do not ask about detector boxes again.
            print(f"{item['name']}: using the saved review in {animals_path.parent}; "
                  "not asking you to click animals or answer boxes.", flush=True)
            track_cmd += ["--no-prompt"]
        t0 = time.time()
        run_step(track_cmd, repo)
        tracked_s = time.time() - t0
        did_track = True
        print(f"{item['name']} tracked in {format_duration(tracked_s)}", flush=True)
        if not segment_is_finished(item):
            raise SystemExit(f"{item['name']} finished tracking but tracks.csv does not cover {n} frames.")
        write_run_settings(item["work"], overlap_mode)
        if manual_seed is not None:
            print_animal_mask_report(item["work"] / "tracks.csv", manual_seed,
                                     item["work"] / "track_overlays")
    summary = item["work"] / "summary.json"
    if summary.exists():
        try:
            json.loads(summary.read_text())
            have_summary = True
        except json.JSONDecodeError:
            have_summary = False
    else:
        have_summary = False
    # A new track must be measured again. An old summary.json would hide the new tracks.
    if did_track or not have_summary:
        run_step([
            sys.executable, "-u", "src/metrics.py",
            "--tracks", str(item["work"] / "tracks.csv"),
            "--zones", str(zones),
            "--out-dir", str(item["work"]),
            "--frames", str(item["frames_dir"]),
            "--fps", str(fps),
        ], repo)
    counts = write_reassigned_summary(summary, item["work"] / "tracks.csv")
    if counts:
        print(f"{item['name']}: {counts['rows']} reassigned_far rows {counts['by_animal']}", flush=True)
    return tracked_s


def parse_args(argv: list[str] | None = None) -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--config", type=Path, default=REPO / "config.yaml", help="Config with a long: block.")
    parser.add_argument("--dry-run", action="store_true",
                        help="Print the segments, frame counts and time estimate. Write nothing.")
    parser.add_argument("--only", type=int, metavar="N",
                        help="Run just segment N (1 is the first 2 minutes). Do not start the others.")
    parser.add_argument("--force", action="store_true",
                        help="Continue after segment 1 even if an animal was lost on more than the allowed share of frames.")
    parser.add_argument("--manual-seed", type=int, metavar="ID",
                        help="On --only N, click animal ID on frame 1 if it has no mask seed. Other IDs keep their masks.")
    return parser.parse_args(argv)


def refuse_segment1_loss(plan: list[dict], overlap_mode: str, lost_limit: float, force: bool,
                         first_bad: int | None = None) -> None:
    """Stop before segment 2 when segment 1 lost an animal on too many frames."""
    item = plan[0]
    if not segment_is_current(item, overlap_mode, first_bad):
        return
    reasons = segment1_stop_reasons(read_csv(item["work"] / "tracks.csv"), lost_limit)
    if not block_after_segment1(reasons, force):
        if reasons and force:
            print("Segment 1 is over the lost-frame limit. Continuing because --force was set.", flush=True)
            for reason in reasons:
                print(f"WARNING {reason}", flush=True)
        return
    raise SystemExit(segment1_stop_message(reasons))


def main(argv: list[str] | None = None) -> int:
    args = parse_args(argv)
    cfg = load_settings(args.config)
    repo = args.config.resolve().parent
    long = cfg["long"]
    for key in ("frames_root", "out_root", "zones"):
        if key not in long:
            raise SystemExit(f"long.{key} is missing from {args.config}")
    video_value = long.get("video") or cfg.get("source_video")
    if not video_value:
        raise SystemExit("Set source_video or long.video in the config. No path is built into the script.")
    video = resolve_path(repo, video_value)
    if not video.is_file():
        raise SystemExit(f"Video not found: {video}")
    zones = resolve_path(repo, long["zones"])
    frames_root = resolve_path(repo, long["frames_root"])
    out_root = resolve_path(repo, long["out_root"])
    segment_s = float(long.get("segment_seconds", 120))
    fps = float(long["fps"]) if long.get("fps") else species_fps(cfg)
    jump_limit = float(long.get("id_jump_px", 200))
    lost_limit = float(long.get("lost_warn_fraction", 0.2))
    near_px = float(cfg["tracking"].get("reid_max_dist_px", 150))
    max_step_px = float(long.get("max_step_px", 150))
    drop_step_px = float(long.get("drop_step_px", 400))
    seconds_per_frame = float(long.get("seconds_per_frame", 10))
    overlap_mode = str(long.get("overlap_mode", "reid"))
    checkpoint = resolve_path(repo, cfg["tracking"]["sam2_checkpoint"])
    if not checkpoint.is_file():
        raise SystemExit(f"SAM 2 checkpoint not found: {checkpoint}")
    if not zones.is_file():
        raise SystemExit(f"Zones file not found: {zones}")

    duration = video_duration_s(video)
    plan = build_plan(duration, segment_s, fps)
    for item in plan:
        item["frames_dir"] = frames_root / item["name"]
        item["work"] = out_root / item["name"]
    if args.only is not None and not 1 <= args.only <= len(plan):
        raise SystemExit(f"--only {args.only} is outside 1..{len(plan)}")
    if args.manual_seed is not None and args.only is None:
        raise SystemExit("--manual-seed needs --only N, so the click is added to one segment and the others are not run.")

    print(format_plan(video, duration, segment_s, fps, plan, seconds_per_frame,
                      frames_root, out_root, overlap_mode), flush=True)
    first_bad = first_foreign_index(plan, drop_step_px)
    if args.dry_run:
        if args.only is not None:
            print(f"only segment {args.only} would be run", flush=True)
        print(f"Identity warning: a one-frame step over {max_step_px:g} px is listed and kept. "
              f"Drop a frame only when the previous frame was measured, the step is over "
              f"{drop_step_px:g} px, and the centre lands in another animal's last measured box.",
              flush=True)
        for line in drop_simulation_lines(plan, drop_step_px, zones):
            print(line, flush=True)
        print(rerun_message(plan, first_bad, seconds_per_frame, drop_step_px), flush=True)
        print("dry run: no frames were written and tracking was not started", flush=True)
        return 0

    write_run_note(out_root)
    print(f"results label: {RUN_LABEL} ({out_root / 'RUN.txt'})", flush=True)

    to_run = plan if args.only is None else [plan[args.only - 1]]
    if args.only is not None:
        full_est = sum(item["frames_est"] for item in plan) * seconds_per_frame
        print(f"this command runs {to_run[0]['name']} only. "
              f"The full video is still about {format_duration(full_est)}.", flush=True)

    began = time.time()
    rate_frames = 0
    rate_seconds = 0.0
    chosen = {item["index"] for item in to_run}
    try:
        for item in to_run:
            left = 0
            for other in plan:
                if other["index"] not in chosen or other["index"] < item["index"]:
                    continue
                if segment_is_current(other, overlap_mode, first_bad):
                    continue
                left += other["frames_est"]
            print(progress_line(item["index"], len(plan), time.time() - began,
                                seconds_left(rate_frames, rate_seconds, left, seconds_per_frame)),
                  flush=True)
            if item["index"] > 1:
                refuse_segment1_loss(plan, overlap_mode, lost_limit, args.force, first_bad)
            tracked_s = run_segment(item, plan, cfg, repo, video, fps, zones, out_root, overlap_mode, first_bad,
                                    args.manual_seed)
            if tracked_s > 0:
                rate_frames += jpg_count(item["frames_dir"])
                rate_seconds += tracked_s
            first_bad = first_foreign_index(plan, drop_step_px)
            write_report(plan, out_root / "segment_report.csv", jump_limit, lost_limit, near_px, max_step_px)
            if item["index"] == 1:
                refuse_segment1_loss(plan, overlap_mode, lost_limit, args.force, first_bad)
    except KeyboardInterrupt:
        print("\nStopped. Finished segments were kept. Run the same command again to continue.", flush=True)
        return 130

    done = sum(1 for item in plan if segment_is_current(item, overlap_mode, first_bad))
    if done == len(plan):
        combine(plan, out_root, zones, fps)
        write_report(plan, out_root / "segment_report.csv", jump_limit, lost_limit, near_px, max_step_px)
    else:
        print(f"{done} of {len(plan)} segments have finished tracks. "
              "Combined tracks wait until all of them are done.", flush=True)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
