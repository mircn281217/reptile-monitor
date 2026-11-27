"""Files shared by review.py and track.py.

animals.json: confirmed animals and every prompt given to SAM 2.
    {"prompts": [{"animal_id": 1, "frame": 1, "box_xyxy": [...], "source": "detector"},
                 {"animal_id": 3, "frame": 1, "point_xy": [x, y], "source": "click"},
                 {"animal_id": 2, "frame": 45, "point_xy": [x, y], "source": "reprompt"}]}
    An animal exists from its first prompt frame onward. IDs are never renumbered.

candidates.json: detector boxes on re-detection frames that overlap no tracked animal.
    {"candidates": [{"candidate_id": "f00020_1", "frame": 20, "box_xyxy": [...],
                     "score": 0.7, "status": "pending" | "accepted" | "rejected",
                     "animal_id": null}]}
"""

from __future__ import annotations

import json
from pathlib import Path


def review_paths(config: dict, work_dir: Path | None) -> dict[str, Path]:
    tracking = config["tracking"]
    if work_dir is None:
        review_dir = tracking["review_dir"]
        tracks_path = tracking["tracks_path"]
        masks_dir = tracking["masks_dir"]
        overlays_dir = tracking["track_overlays_dir"]
    else:
        work_dir = work_dir.resolve()
        review_dir = work_dir / "review"
        tracks_path = work_dir / "tracks.csv"
        masks_dir = work_dir / "masks"
        overlays_dir = work_dir / "track_overlays"
    return {
        "review_dir": review_dir,
        "animals": review_dir / "animals.json",
        "candidates": review_dir / "candidates.json",
        "tracks": tracks_path,
        "masks": masks_dir,
        "overlays": overlays_dir,
    }


def load_animals(path: Path) -> dict:
    if not path.exists():
        return {"prompts": []}
    return json.loads(path.read_text())


def save_animals(path: Path, animals: dict) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    animals["prompts"].sort(key=lambda item: (item["frame"], item["animal_id"]))
    path.write_text(json.dumps(animals, indent=2) + "\n")


def animal_ids(animals: dict) -> list[int]:
    return sorted({int(item["animal_id"]) for item in animals["prompts"]})


def first_frames(animals: dict) -> dict[int, int]:
    first: dict[int, int] = {}
    for item in animals["prompts"]:
        animal_id = int(item["animal_id"])
        first[animal_id] = min(first.get(animal_id, item["frame"]), item["frame"])
    return first


def next_animal_id(animals: dict) -> int:
    ids = animal_ids(animals)
    return (max(ids) + 1) if ids else 1


def load_candidates(path: Path) -> dict:
    if not path.exists():
        return {"candidates": []}
    return json.loads(path.read_text())


def save_candidates(path: Path, candidates: dict) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    candidates["candidates"].sort(key=lambda item: (item["frame"], item["candidate_id"]))
    path.write_text(json.dumps(candidates, indent=2) + "\n")


def box_iou(a: list[float], b: list[float]) -> float:
    iw = max(0.0, min(a[2], b[2]) - max(a[0], b[0]))
    ih = max(0.0, min(a[3], b[3]) - max(a[1], b[1]))
    inter = iw * ih
    union = (a[2] - a[0]) * (a[3] - a[1]) + (b[2] - b[0]) * (b[3] - b[1]) - inter
    return inter / union if union > 0 else 0.0
