"""Keep animal IDs through overlaps (tracking.overlap_mode: reid).

Pure Python and numpy, no SAM 2, so it can be tested on its own (tests/test_reid.py).

Rows are tracks.csv rows as dicts: frame, t_seconds, animal_id, cx, cy, area,
x0, y0, x1, y1, visible, position_status. Boxes are [x0, y0, x1, y1] in pixels.

position_status:
    measured          the mask saw the animal (visible = 1)
    inferred_overlap  hidden because its mask fell inside another animal's mask;
                      the row carries the last measured box, visible stays 0
    reassigned_far    a held or lost ID was given a detector box farther than the
                      near limit. A guess, not a measurement: visible stays 0
    lost              not seen, no position
"""

from __future__ import annotations

import csv
import json
import math
from pathlib import Path
from typing import Iterable

from animals_io import box_iou

MEASURED = "measured"
INFERRED_OVERLAP = "inferred_overlap"
REASSIGNED_FAR = "reassigned_far"
LOST = "lost"
MANUAL_SEED = "manual_seed"
POSITION_FIELDS = ("cx", "cy", "x0", "y0", "x1", "y1")


def add_manual_seed_prompt(animals: dict, animal_id: int, frame: int,
                           points: list[tuple[float, float]]) -> dict:
    """Clicks for one existing ID. Every other prompt is left unchanged."""
    known = {int(item["animal_id"]) for item in animals.get("prompts", [])}
    if animal_id not in known:
        raise ValueError(f"animal {animal_id} is not one of the confirmed IDs {sorted(known)}.")
    if not points:
        raise ValueError(f"No clicks for animal {animal_id}.")
    prompts = [item for item in animals["prompts"]
               if not (int(item["animal_id"]) == animal_id and item.get("source") == MANUAL_SEED)]
    prompts.append({
        "animal_id": animal_id,
        "frame": frame,
        "points_xy": [[float(x), float(y)] for x, y in points],
        "source": MANUAL_SEED,
    })
    return {"prompts": prompts}


def prompts_on_seeded_frame(prompts: dict[int, dict]) -> dict[int, dict]:
    """Which frame-1 prompts to keep when the other animals already have mask seeds.

    Old clicks are dropped so the previous segment's masks are what SAM follows.
    A manual seed is a new click for an ID that has no mask, and it is kept.
    """
    return {animal_id: prompt for animal_id, prompt in prompts.items()
            if prompt.get("source") == MANUAL_SEED}


def prompt_points(prompt: dict) -> list:
    """One click or several, all on the same animal. A box prompt has no points."""
    if "points_xy" in prompt:
        return [list(point) for point in prompt["points_xy"]]
    if "point_xy" in prompt:
        return [list(prompt["point_xy"])]
    return []


def prompt_known_box(prompt: dict) -> list[float]:
    """A box for matching. Several clicks use the box around all of them."""
    if "box_xyxy" in prompt:
        return [float(value) for value in prompt["box_xyxy"]]
    points = prompt_points(prompt)
    xs = [point[0] for point in points]
    ys = [point[1] for point in points]
    return [min(xs), min(ys), max(xs), max(ys)]


def box_centre(box: list[float]) -> tuple[float, float]:
    return (box[0] + box[2]) / 2, (box[1] + box[3]) / 2


def row_box(row: dict) -> list[float]:
    return [float(row[key]) for key in ("x0", "y0", "x1", "y1")]


# Written beside masks/ when a segment finishes. The next segment reads it so a
# box measured several segments ago is still a real last position.
LAST_MEASURED_FILE = "last_measured.json"


def update_last_measured(last: dict[int, dict], rows: Iterable[dict]) -> None:
    """Record each animal's newest measured row in `last` (animal_id -> row copy).

    Only rows with position_status "measured" count, so a held or lost row can
    never replace a real measurement.
    """
    for row in rows:
        if row.get("position_status") == MEASURED:
            last[int(row["animal_id"])] = dict(row)


def _tracks_rows(path: Path) -> list[dict]:
    with path.open(newline="") as handle:
        rows = list(csv.DictReader(handle))
    for row in rows:
        row.setdefault("position_status", MEASURED if row.get("visible") == "1" else LOST)
    return rows


def _row_from_saved(animal_id: int, item: dict) -> dict:
    return {
        "animal_id": animal_id,
        "frame": int(item["frame"]),
        "cx": float(item["cx"]), "cy": float(item["cy"]),
        "x0": float(item["x0"]), "y0": float(item["y0"]),
        "x1": float(item["x1"]), "y1": float(item["y1"]),
        "area": 0, "visible": 1, "position_status": MEASURED,
    }


def write_last_measured(segment: Path, last: dict[int, dict]) -> Path:
    """Save each animal's last measured box next to masks/ for the next segment."""
    animals = {}
    for animal_id, row in sorted(last.items()):
        if row.get("x0") in ("", None):
            continue
        animals[str(animal_id)] = {
            "frame": int(row["frame"]),
            "cx": float(row["cx"]), "cy": float(row["cy"]),
            "x0": float(row["x0"]), "y0": float(row["y0"]),
            "x1": float(row["x1"]), "y1": float(row["y1"]),
        }
    segment.mkdir(parents=True, exist_ok=True)
    path = segment / LAST_MEASURED_FILE
    path.write_text(json.dumps({"animals": animals}, indent=2) + "\n")
    return path


def earlier_segment(segment: Path) -> Path | None:
    """seg_006 -> seg_005 in the same folder, when that folder exists."""
    name = segment.name
    if not name.startswith("seg_"):
        return None
    try:
        index = int(name.split("_", 1)[1])
    except ValueError:
        return None
    if index <= 1:
        return None
    earlier = segment.parent / f"seg_{index - 1:03d}"
    return earlier if earlier.is_dir() else None


def carried_boxes(segment: Path) -> dict[int, dict]:
    """Last measured box of every animal the next segment should still know.

    A box measured in an earlier segment stays when this segment never measured
    that animal. last_measured.json is that record when this segment wrote one.
    Without the file, tracks.csv is used, then earlier seg_NNN folders fill the
    animals this segment left unmeasured.
    """
    saved = segment / LAST_MEASURED_FILE
    if saved.is_file():
        data = json.loads(saved.read_text())
        return {int(animal_id): _row_from_saved(int(animal_id), item)
                for animal_id, item in data.get("animals", {}).items()}
    found: dict[int, dict] = {}
    tracks = segment / "tracks.csv"
    if tracks.is_file():
        update_last_measured(found, _tracks_rows(tracks))
    earlier = earlier_segment(segment)
    if earlier is not None:
        for animal_id, row in carried_boxes(earlier).items():
            found.setdefault(animal_id, row)
    return found


def hold_suppressed(row: dict, last: dict | None) -> dict:
    """Return the row for an animal hidden by an overlap, holding its last measured box.

    `row` is this frame's (not visible) row for the animal; `last` is its last
    measured row, or None if it was never measured. Neither input is changed.
    The result keeps visible = 0 and area = 0, and is marked inferred_overlap.
    Without a last measurement there is nothing to hold, so the row stays lost.
    """
    held = dict(row)
    held.update(visible=0, area=0)
    if last is None:
        held.update({key: "" for key in POSITION_FIELDS}, position_status=LOST)
        return held
    held.update({key: last[key] for key in POSITION_FIELDS}, position_status=INFERRED_OVERLAP)
    return held


def match_score(box: list[float], known: list[float], min_iou: float, max_dist_px: float) -> float | None:
    """Score one box against one last known box; None if they cannot be the same animal.

    A pair qualifies when IoU >= min_iou or the centres are at most max_dist_px apart.
    Score = IoU + closeness, where closeness = 1 - distance / max_dist_px (0 when farther).
    """
    iou = box_iou(box, known)
    (bx, by), (kx, ky) = box_centre(box), box_centre(known)
    dist = math.hypot(bx - kx, by - ky)
    if iou < min_iou and dist > max_dist_px:
        return None
    return iou + max(0.0, 1.0 - dist / max_dist_px)


def centre_distance(box: list[float], known: list[float]) -> float:
    (bx, by), (kx, ky) = box_centre(box), box_centre(known)
    return math.hypot(bx - kx, by - ky)


def far_distance_limit(missing_s: float, base_px: float, growth_px_per_s: float, cap_px: float) -> float:
    """How far a held or lost animal may be matched, in pixels.

    At zero seconds missing this is base_px, the same near limit as a short gap.
    It then grows by growth_px_per_s and never goes past cap_px.
    """
    missing = max(0.0, float(missing_s))
    return min(float(cap_px), float(base_px) + float(growth_px_per_s) * missing)


def centre_in_box(point: tuple[float, float], box: list[float]) -> bool:
    """True when the centre sits inside the box, edges included."""
    x, y = point
    return box[0] <= x <= box[2] and box[1] <= y <= box[3]


def foreign_spot(point: tuple[float, float], animal_id: int, spots: dict) -> int | None:
    """Another animal's box that contains this centre, or None.

    `spots` maps animal_id to a box or to a tracks row with x0, y0, x1, y1.
    An animal is allowed to sit inside its own box.
    """
    for other, spot in spots.items():
        if int(other) == int(animal_id):
            continue
        box = spot if isinstance(spot, (list, tuple)) else row_box(spot)
        if centre_in_box((float(point[0]), float(point[1])), [float(v) for v in box]):
            return int(other)
    return None


def _centre_of(row: dict) -> tuple[float, float] | None:
    if row.get("cx") in ("", None) or row.get("cy") in ("", None):
        return None
    return float(row["cx"]), float(row["cy"])


def drop_reason(row: dict, previous: tuple[float, float] | None, spots: dict, drop_step_px: float) -> int | None:
    """Other animal's id if this measured row should be dropped, else None.

    All three have to be true. A walker who reaches the spot in small steps is kept,
    and so is palm-box wobble under drop_step_px. The 150 px warning is a separate limit.
    - the previous frame of this animal was measured (`previous` is that centre)
    - the step from that centre is larger than drop_step_px
    - the new centre is inside another animal's last measured box
    """
    if row.get("position_status") != MEASURED:
        return None
    point = _centre_of(row)
    if point is None or previous is None:
        return None
    step = math.hypot(point[0] - previous[0], point[1] - previous[1])
    if step <= drop_step_px:
        return None
    return foreign_spot(point, int(row["animal_id"]), spots)


def drop_foreign_spots(rows: list[dict], last_measured: dict[int, dict],
                       previous: dict[int, tuple[float, float]] | None = None,
                       drop_step_px: float = 400) -> list[tuple[int, int]]:
    """Drop a measured row that jumped from the previous measured frame onto another ID.

    The row becomes lost, with no coordinates. `last_measured` is not changed.
    `previous` maps animal_id to the centre of the previous frame, and only when
    that frame was measured. Returns (animal_id, other_id) for each dropped row.
    """
    previous = previous or {}
    dropped = []
    for row in rows:
        other = drop_reason(row, previous.get(int(row["animal_id"])), last_measured, drop_step_px)
        if other is None:
            continue
        row.update(cx="", cy="", area=0, x0="", y0="", x1="", y1="", visible=0, position_status=LOST)
        dropped.append((int(row["animal_id"]), other))
    return dropped


def simulate_drops(rows: list[dict], drop_step_px: float) -> list[dict]:
    """Walk rows in frame order and return the ones the drop rule would remove.

    A dropped frame is not measured on the next frame, and it does not update
    that animal's last box. reassigned_far is not a measurement and is not dropped.
    Frame numbers must be the real sequence: frame 5 is the previous frame of frame 6.
    """
    by_frame: dict[int, list[dict]] = {}
    for row in rows:
        by_frame.setdefault(int(row["frame"]), []).append(row)
    last_box: dict[int, dict] = {}
    # animal_id -> (frame, cx, cy) of the last kept measured frame
    kept: dict[int, tuple[int, float, float]] = {}
    dropped = []
    for frame in sorted(by_frame):
        for row in by_frame[frame]:
            animal_id = int(row["animal_id"])
            if row.get("position_status") != MEASURED:
                continue
            point = _centre_of(row)
            if point is None:
                continue
            prior = kept.get(animal_id)
            previous = (prior[1], prior[2]) if prior is not None and prior[0] == frame - 1 else None
            other = drop_reason(row, previous, last_box, drop_step_px)
            if other is not None:
                dropped.append({
                    "frame": frame, "animal_id": animal_id, "other": other,
                    "segment": row.get("segment", ""), "cx": point[0], "cy": point[1],
                })
                continue
            box = row_box(row)
            last_box[animal_id] = {"x0": box[0], "y0": box[1], "x1": box[2], "y1": box[3]}
            kept[animal_id] = (frame, point[0], point[1])
    return dropped


def mark_reassigned_far(row: dict) -> dict:
    """The row for a far guess. Coordinates stay. It is not a measurement."""
    out = dict(row)
    out.update(visible=0, area=0, position_status=REASSIGNED_FAR)
    return out


def match_held_boxes(boxes: list[list[float]], held: dict[int, list[float]],
                     visible: dict[int, list[float]], limits: dict[int, float],
                     near_px: float, min_iou: float) -> tuple[dict[int, int], dict[int, int], dict[int, float]]:
    """Match detector boxes to held or lost IDs.

    Returns (near, far, qualified_far). near and far map animal_id to an index
    into `boxes`. qualified_far maps an ID to its closest far distance, including
    an ID that lost the box to someone else.

    A box already claimed by a visible animal (IoU >= min_iou, or centres within
    near_px) is skipped. Best pair first: near pairs before far pairs, then the
    better score, then the lower ID, then the lower box index. Each box goes to
    one animal and each animal gets one box.

    A pair is near when IoU >= min_iou or the centres are within near_px.
    A pair is far when it is not near and the distance is within that animal's
    own limit (from far_distance_limit). A far pair is a guess.
    """
    consumed = set(match_boxes(boxes, visible, min_iou, near_px).values()) if visible else set()
    free = [index for index in range(len(boxes)) if index not in consumed]
    pairs = []
    qualified: dict[int, float] = {}
    for animal_id, known_box in held.items():
        limit = float(limits.get(animal_id, near_px))
        for index in free:
            box = boxes[index]
            dist = centre_distance(box, known_box)
            iou = box_iou(box, known_box)
            # A box sitting on some other ID's last spot belongs to that ID, not this one.
            if foreign_spot(box_centre(box), animal_id, {**visible, **held}) is not None:
                continue
            if iou >= min_iou or dist <= near_px:
                score = iou + max(0.0, 1.0 - dist / near_px if near_px else 0.0)
                pairs.append((0, -score, int(animal_id), index))
            elif dist <= limit:
                pairs.append((1, dist, int(animal_id), index))
                best = qualified.get(int(animal_id))
                if best is None or dist < best:
                    qualified[int(animal_id)] = dist
    near: dict[int, int] = {}
    far: dict[int, int] = {}
    used: set[int] = set()
    taken: set[int] = set()
    for kind, _, animal_id, index in sorted(pairs):
        if animal_id in taken or index in used:
            continue
        taken.add(animal_id)
        used.add(index)
        if kind == 0:
            near[animal_id] = index
        else:
            far[animal_id] = index
    return near, far, qualified


def far_swap_pairs(qualified_far: dict[int, float], near: dict[int, int]) -> list[tuple[int, int]]:
    """Pairs of IDs that were both far from their last position on this frame.

    An ID that won a near box is left out. Two far IDs can be swapped even when
    only one of them was given the box.
    """
    ids = sorted(animal_id for animal_id in qualified_far if animal_id not in near)
    return [(ids[i], ids[j]) for i in range(len(ids)) for j in range(i + 1, len(ids))]


def match_boxes(boxes: list[list[float]], known: dict[int, list[float]],
                min_iou: float, max_dist_px: float) -> dict[int, int]:
    """Match detection boxes to animal IDs: returns animal_id -> index into `boxes`.

    `known` holds each ID's last known box. The best-scoring pairs are taken
    first; each box gets at most one ID and each ID at most one box. A leftover
    box gets no ID, and an ID with no box is simply absent from the result (its
    last known position is not changed here). Ties go to the lower ID, then the
    lower box index, so the result is repeatable.
    """
    pairs = []
    for animal_id, known_box in known.items():
        for index, box in enumerate(boxes):
            score = match_score(box, known_box, min_iou, max_dist_px)
            if score is not None:
                pairs.append((-score, animal_id, index))
    matched: dict[int, int] = {}
    used: set[int] = set()
    for _, animal_id, index in sorted(pairs):
        if animal_id not in matched and index not in used:
            matched[animal_id] = index
            used.add(index)
    return matched
