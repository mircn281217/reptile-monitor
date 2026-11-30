"""Keep animal IDs through overlaps (tracking.overlap_mode: reid).

Pure Python and numpy, no SAM 2, so it can be tested on its own (tests/test_reid.py).

Rows are tracks.csv rows as dicts: frame, t_seconds, animal_id, cx, cy, area,
x0, y0, x1, y1, visible, position_status. Boxes are [x0, y0, x1, y1] in pixels.

position_status:
    measured          the mask saw the animal (visible = 1)
    inferred_overlap  hidden because its mask fell inside another animal's mask;
                      the row carries the last measured box, visible stays 0
    lost              not seen, no position
"""

from __future__ import annotations

import math
from typing import Iterable

from animals_io import box_iou

MEASURED = "measured"
INFERRED_OVERLAP = "inferred_overlap"
LOST = "lost"
POSITION_FIELDS = ("cx", "cy", "x0", "y0", "x1", "y1")


def box_centre(box: list[float]) -> tuple[float, float]:
    return (box[0] + box[2]) / 2, (box[1] + box[3]) / 2


def row_box(row: dict) -> list[float]:
    return [float(row[key]) for key in ("x0", "y0", "x1", "y1")]


def update_last_measured(last: dict[int, dict], rows: Iterable[dict]) -> None:
    """Record each animal's newest measured row in `last` (animal_id -> row copy).

    Only rows with position_status "measured" count, so a held or lost row can
    never replace a real measurement.
    """
    for row in rows:
        if row.get("position_status") == MEASURED:
            last[int(row["animal_id"])] = dict(row)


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
