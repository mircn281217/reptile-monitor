"""Track each confirmed animal through the clip with SAM 2 (pretrained, no training).

Reads animals.json from review.py. Processes the clip in chunks: each chunk is a
fresh SAM 2 session seeded with the last masks of the previous chunk, so animal
IDs carry across. Any frame with a prompt in animals.json (an accepted candidate
or a --reprompt click) starts a new chunk.

Every `redetect_every` frames the detector runs again. A tortoise box that
overlaps no tracked animal becomes a candidate. In a terminal you are asked to
accept or reject it on the spot; otherwise it is saved as pending for
`review.py candidates`. If the terminal is not interactive, those boxes are
not saved as pending: the run stops and tells you to use a terminal.

--seed-from DIR is for scripts/run_long.py. It starts this clip's first frame
from the previous segment's last mask and last measured boxes, so the same
animal IDs continue. A prompt on that first frame is ignored, because it would
point at where the animal stood at the start of the video.

If two IDs land on one animal (tracking.duplicate_max_overlap), overlap_mode
decides what happens. "drop" marks the weaker ID not visible (lost) for the rest
of the chunk. "reid" (src/reid.py) instead holds the weaker ID at its last
measured box as inferred_overlap, and at each chunk start matches detector
boxes to IDs that are held or lost (reid_min_iou, reid_max_dist_px) and
re-prompts SAM 2 with the matched box. After a longer absence the distance
limit grows (reid_far_growth_px_per_s, reid_far_max_dist_px). A match past
the near limit is position_status "reassigned_far", not "measured".

Writes tracks.csv (frame, t_seconds, animal_id, cx, cy, area, x0, y0, x1, y1,
visible, position_status), one PNG mask per frame (pixel value = animal_id),
overlay images, and an overlay strip. position_status is "measured" (the mask
saw the animal), "inferred_overlap" (reid mode only), "reassigned_far"
(a far guess) or "lost".
"""

from __future__ import annotations

import argparse
import contextlib
import csv
import json
import os
import shutil
import sys
import time
from pathlib import Path

import numpy as np
import torch
from PIL import Image, ImageDraw, ImageFont

from animals_io import (
    animal_ids, box_iou, first_frames, load_animals, load_candidates, review_paths,
    save_animals, save_candidates,
)
from detect import ROOT, Detector, frame_number, list_frames, load_config
from reid import (
    INFERRED_OVERLAP, MEASURED, REASSIGNED_FAR, carried_boxes, drop_foreign_spots,
    far_distance_limit, far_swap_pairs, hold_suppressed, mark_reassigned_far,
    match_held_boxes, prompt_known_box, prompt_points, prompts_on_seeded_frame, row_box,
    update_last_measured, write_last_measured,
)

COLUMNS = ["frame", "t_seconds", "animal_id", "cx", "cy", "area", "x0", "y0", "x1", "y1", "visible",
           "position_status"]
OVERLAP_MODES = ("drop", "reid")
PALETTE = [(80, 220, 120), (70, 170, 255), (255, 170, 40), (230, 80, 230), (255, 80, 80),
           (60, 230, 230), (200, 200, 60), (160, 120, 255)]
CHUNK_DIR = ROOT / ".cache" / "sam2_chunk"


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--config", type=Path, default=ROOT / "config.yaml", help="Path to config.yaml.")
    parser.add_argument("--work-dir", type=Path,
                        help="Read/write review files, tracks.csv, masks and overlays under DIR (for test runs).")
    parser.add_argument("--seed-from", type=Path, metavar="DIR",
                        help="Start at the first frame from DIR's last masks and tracks.csv "
                             "(the previous segment). Used by scripts/run_long.py.")
    parser.add_argument("--start", type=int, metavar="FRAME",
                        help="Keep results before FRAME and re-track from FRAME, seeded with the saved masks there.")
    parser.add_argument("--reprompt", nargs=4, metavar=("FRAME", "ID", "X", "Y"),
                        help="Correct animal ID with one click at pixel X Y on FRAME, then re-track from FRAME.")
    parser.add_argument("--no-prompt", action="store_true",
                        help="Never ask about candidates; save them as pending for review.py candidates.")
    parser.add_argument("--no-redetect", action="store_true", help="Skip re-detection.")
    parser.add_argument("--strip", type=int, nargs="+", metavar="FRAME",
                        help="Frames for the overlay strip. Default: 7 evenly spaced frames.")
    return parser.parse_args()


def pick_sam_device(name: str) -> torch.device:
    if name != "auto":
        return torch.device(name)
    if torch.cuda.is_available():
        return torch.device("cuda")
    if torch.backends.mps.is_available():
        return torch.device("mps")
    return torch.device("cpu")


def build_predictor(tracking: dict, device: torch.device):
    from sam2.build_sam import build_sam2_video_predictor

    return build_sam2_video_predictor(tracking["sam2_config"], str(tracking["sam2_checkpoint"]), device=device)


def amp_context(device: torch.device):
    # bfloat16 autocast as in the SAM 2 notebooks, CUDA only; MPS and CPU run float32.
    if device.type == "cuda":
        return torch.autocast("cuda", dtype=torch.bfloat16)
    return contextlib.nullcontext()


def link_chunk(paths: list[Path]) -> Path:
    # SAM 2 sorts a JPEG folder by int(file stem), so each chunk gets 00000.jpg, 00001.jpg, ...
    shutil.rmtree(CHUNK_DIR, ignore_errors=True)
    CHUNK_DIR.mkdir(parents=True)
    for index, path in enumerate(paths):
        os.symlink(path.resolve(), CHUNK_DIR / f"{index:05d}.jpg")
    return CHUNK_DIR


def drop_duplicates(scores: torch.Tensor, ids: list[int], max_overlap: float) -> list[tuple[int, int]]:
    """Find IDs whose mask lies mostly inside another ID's mask (two IDs on one animal).

    The ID with the weaker peak logit is dropped: its scores are set to -inf in place.
    Returns (dropped_id, kept_id) pairs.
    """
    masks = scores > 0
    areas = masks.flatten(1).sum(1)
    peaks = scores.flatten(1).max(1).values
    dropped: list[tuple[int, int]] = []
    gone: set[int] = set()
    for a in range(len(ids)):
        for b in range(a + 1, len(ids)):
            if a in gone or b in gone:
                continue
            smaller = int(min(areas[a], areas[b]))
            if smaller == 0:
                continue
            overlap = int((masks[a] & masks[b]).sum()) / smaller
            if overlap > max_overlap:
                weak, strong = (a, b) if peaks[a] < peaks[b] else (b, a)
                scores[weak] = float("-inf")
                gone.add(weak)
                dropped.append((ids[weak], ids[strong]))
    return dropped


def label_map(logits: torch.Tensor, obj_ids: list[int], allowed: set[int], min_area: int,
              max_overlap: float) -> tuple[np.ndarray, list[tuple[int, int]]]:
    """One uint8 image per frame: pixel = animal_id, 0 = background. Overlaps go to the higher logit.

    Also returns (dropped_id, kept_id) pairs from drop_duplicates.
    """
    scores = logits[:, 0].float()
    keep = [i for i, obj_id in enumerate(obj_ids) if obj_id in allowed]
    height, width = scores.shape[-2:]
    if not keep:
        return np.zeros((height, width), dtype=np.uint8), []
    scores = scores[keep].clone()
    kept_ids = [obj_ids[i] for i in keep]
    dropped = drop_duplicates(scores, kept_ids, max_overlap)
    ids = torch.tensor(kept_ids, dtype=torch.uint8, device=scores.device)
    best_score, best = scores.max(dim=0)
    labels = torch.where(best_score > 0, ids[best], torch.zeros_like(ids[best]))
    labels = labels.cpu().numpy()
    for obj_id in np.unique(labels):
        if obj_id and (labels == obj_id).sum() < min_area:
            labels[labels == obj_id] = 0
    return labels, dropped


def rows_for_frame(frame: int, t_seconds: float, labels: np.ndarray, ids: list[int]) -> list[dict]:
    rows = []
    for animal_id in ids:
        ys, xs = np.nonzero(labels == animal_id)
        row = {"frame": frame, "t_seconds": t_seconds, "animal_id": animal_id}
        if len(xs):
            row.update(cx=round(float(xs.mean()), 2), cy=round(float(ys.mean()), 2), area=int(len(xs)),
                       x0=int(xs.min()), y0=int(ys.min()), x1=int(xs.max()), y1=int(ys.max()), visible=1,
                       position_status="measured")
        else:
            row.update(cx="", cy="", area=0, x0="", y0="", x1="", y1="", visible=0, position_status="lost")
        rows.append(row)
    return rows


def mask_boxes(labels: np.ndarray) -> dict[int, list[float]]:
    boxes = {}
    for animal_id in np.unique(labels):
        if animal_id:
            ys, xs = np.nonzero(labels == animal_id)
            boxes[int(animal_id)] = [float(xs.min()), float(ys.min()), float(xs.max()), float(ys.max())]
    return boxes


class Run:
    def __init__(self, args: argparse.Namespace) -> None:
        self.args = args
        self.config = load_config(args.config)
        self.tracking = self.config["tracking"]
        self.paths = review_paths(self.config, args.work_dir)
        self.frames = list_frames(self.config["frames_dir"])
        self.numbers = [frame_number(p) for p in self.frames]
        self.index = {n: i for i, n in enumerate(self.numbers)}
        self.fps = float(self.config["fps"])
        self.interactive = sys.stdin.isatty() and not args.no_prompt
        self.detector: Detector | None = None
        self.rows: dict[int, list[dict]] = {}
        self.device = pick_sam_device(str(self.tracking.get("device", "auto")))
        self.predictor = None
        self.overlap_mode = str(self.tracking.get("overlap_mode", "drop"))
        if self.overlap_mode not in OVERLAP_MODES:
            raise SystemExit(f"tracking.overlap_mode must be one of {OVERLAP_MODES}, got {self.overlap_mode!r}")
        self.reid = self.overlap_mode == "reid"
        self.last_measured: dict[int, dict] = {}
        self.held: set[int] = set()
        # IDs matched past the near distance. Their rows stay reassigned_far.
        self.far_assigned: set[int] = set()
        # Pairs that were both far from their last position on the same frame.
        self.swap_pairs: set[tuple[int, int]] = set()
        # Seconds already missing at the first frame of this clip (previous segment).
        self.missing_base_s: dict[int, float] = {}
        # Frame in THIS clip of the last real measurement. Far guesses do not set it.
        self.measured_here: dict[int, int] = {}
        # Centre of the previous segment's last frame, when that frame was measured.
        # Used only for this segment's first frame, so a jump across the cut can be dropped.
        self.carried_measured: dict[int, tuple[float, float]] = {}
        # LONG RUN: set by --seed-from. Left false for a normal clip.
        self.seeded_from_previous = False

    # ------------------------------------------------------------------ setup

    def t_seconds(self, frame: int) -> float:
        return round((frame - self.numbers[0]) / self.fps, 3)

    def apply_reprompt(self) -> int:
        frame, animal_id, x, y = self.args.reprompt
        frame, animal_id, x, y = int(frame), int(animal_id), float(x), float(y)
        animals = load_animals(self.paths["animals"])
        if animal_id not in animal_ids(animals):
            raise SystemExit(f"animal {animal_id} is not in {self.paths['animals']}; known: {animal_ids(animals)}")
        if frame not in self.index:
            raise SystemExit(f"frame {frame} is not in {self.config['frames_dir']}")
        animals["prompts"] = [p for p in animals["prompts"] if not (p["animal_id"] == animal_id and p["frame"] == frame)]
        animals["prompts"].append({"animal_id": animal_id, "frame": frame, "point_xy": [x, y], "source": "reprompt"})
        save_animals(self.paths["animals"], animals)
        print(f"reprompt: animal {animal_id} at ({x:.0f}, {y:.0f}) on frame {frame}")
        return frame

    def load_kept(self, start: int) -> dict[int, np.ndarray]:
        """Keep rows before `start` and return the saved masks at `start` as seeds."""
        tracks = self.paths["tracks"]
        mask_path = self.paths["masks"] / f"{start:05d}.png"
        if not tracks.exists() or not mask_path.exists():
            raise SystemExit(f"--start/--reprompt need an earlier run: missing {tracks} or {mask_path}")
        with tracks.open() as handle:
            for row in csv.DictReader(handle):
                frame = int(row["frame"])
                if frame < start:
                    # Files written before position_status existed hold measured rows only.
                    row.setdefault("position_status", "measured" if row["visible"] == "1" else "lost")
                    self.rows.setdefault(frame, []).append(row)
        if self.reid and self.rows:
            for frame in sorted(self.rows):
                update_last_measured(self.last_measured, self.rows[frame])
                for row in self.rows[frame]:
                    if row.get("position_status") == MEASURED:
                        self.measured_here[int(row["animal_id"])] = frame
            self.held = {int(r["animal_id"]) for r in self.rows[max(self.rows)]
                         if r["position_status"] == INFERRED_OVERLAP}
        labels = np.array(Image.open(mask_path))
        return {int(i): labels == i for i in np.unique(labels) if i}

    def load_previous_segment(self, prev: Path) -> dict[int, np.ndarray]:
        """LONG RUN: seed frame 1 from the previous segment so IDs stay the same.

        scripts/run_long.py passes --seed-from. The last mask seeds animals that
        were visible. Last measured boxes are read from this folder and, when an
        animal was not measured here, from earlier segments. Animal 2's palm box
        from segment 1 is still known while tracking segment 7. Nothing here is
        written back to the seed folder.
        """
        prev = prev.resolve()
        tracks = prev / "tracks.csv"
        if not tracks.exists():
            raise SystemExit(f"--seed-from: no tracks.csv in {prev}")
        rows_by_id: dict[int, list[dict]] = {}
        with tracks.open(newline="") as handle:
            for row in csv.DictReader(handle):
                row.setdefault("position_status", "measured" if row["visible"] == "1" else "lost")
                rows_by_id.setdefault(int(row["animal_id"]), []).append(row)
        if not rows_by_id:
            raise SystemExit(f"--seed-from: {tracks} has no rows")
        last_frame = max(int(row["frame"]) for rows in rows_by_id.values() for row in rows)
        mask_path = prev / "masks" / f"{last_frame:05d}.png"
        if not mask_path.exists():
            raise SystemExit(f"--seed-from: missing the last mask {mask_path}")
        labels = np.array(Image.open(mask_path))
        if labels.ndim != 2:
            raise SystemExit(f"--seed-from: expected a one-channel mask, got shape {labels.shape}")
        seeds = {int(i): labels == i for i in np.unique(labels) if i}
        self.last_measured.update(carried_boxes(prev))
        measured_here = {}
        for animal_id, rows in rows_by_id.items():
            rows.sort(key=lambda row: int(row["frame"]))
            update_last_measured(measured_here, rows)
            if rows[-1]["position_status"] == INFERRED_OVERLAP:
                self.held.add(animal_id)
            if rows[-1].get("position_status") == MEASURED and rows[-1].get("cx") not in ("", None):
                self.carried_measured[animal_id] = (float(rows[-1]["cx"]), float(rows[-1]["cy"]))
        for animal_id in self.last_measured:
            if animal_id in measured_here:
                gap = last_frame - int(measured_here[animal_id]["frame"])
            else:
                # Not measured in the seed segment. The box is from an earlier one.
                gap = last_frame
            self.missing_base_s[animal_id] = max(0.0, gap) / self.fps
        older = sorted(animal_id for animal_id in self.last_measured if animal_id not in measured_here)
        self.seeded_from_previous = True
        print(f"seeded from {prev.name}: mask {mask_path.name}, "
              f"visible IDs {sorted(seeds)}, held {sorted(self.held)}")
        print(f"  last measured boxes: {sorted(self.last_measured)}; from earlier segments: {older}")
        return seeds

    # ------------------------------------------------------------- tracking

    def run(self) -> None:
        if not self.paths["animals"].exists():
            raise SystemExit(f"No {self.paths['animals']}. Run: python src/review.py first-frame")
        seed_from = getattr(self.args, "seed_from", None)
        if seed_from and (self.args.reprompt or self.args.start):
            # Checked before --reprompt writes, so a bad combination does not change animals.json.
            raise SystemExit("--seed-from starts a new segment at its first frame. "
                             "Do not combine it with --start or --reprompt.")
        start = self.apply_reprompt() if self.args.reprompt else (self.args.start or self.numbers[0])
        if seed_from:
            seeds = self.load_previous_segment(Path(seed_from))
        else:
            seeds = self.load_kept(start) if start != self.numbers[0] else {}
        self.drop_stale_candidates(start)

        print(f"SAM 2 device: {self.device}   frames {start}..{self.numbers[-1]}   fps {self.fps}")
        self.predictor = build_predictor(self.tracking, self.device)
        self.paths["masks"].mkdir(parents=True, exist_ok=True)

        s = start
        last = self.numbers[-1]
        began = time.time()
        while True:
            animals = load_animals(self.paths["animals"])
            prompt_frames = sorted({p["frame"] for p in animals["prompts"] if p["frame"] > s})
            e = min([self.numbers[min(self.index[s] + int(self.tracking["chunk_size"]), len(self.numbers) - 1)]]
                    + prompt_frames[:1])
            stop_at, seeds = self.run_chunk(s, e, seeds, animals)
            s = stop_at if stop_at is not None else e
            if stop_at is None and e == last:
                break
        print(f"tracked in {time.time() - began:.0f}s")
        self.write_tracks()
        self.write_reid_flags()
        self.write_overlays(start)

    def run_chunk(self, s: int, e: int, seeds: dict[int, np.ndarray], animals: dict):
        first = first_frames(animals)
        ids = animal_ids(animals)
        prompts = {p["animal_id"]: p for p in animals["prompts"] if p["frame"] == s}
        # LONG RUN: --seed-from. Drop old clicks on the first frame so SAM 2 follows
        # the previous segment's masks. A manual seed click is for an ID with no
        # mask, and it is the only frame-1 prompt that is kept.
        if self.seeded_from_previous and s == self.numbers[0] and prompts:
            kept = prompts_on_seeded_frame(prompts)
            if set(kept) != set(prompts):
                print("  starting from the previous segment's masks; frame 1 prompts are not used")
            if kept:
                print(f"  manual seed click kept for animal {sorted(kept)}")
            prompts = kept
        for animal_id, prompt in prompts.items():
            if prompt.get("source") == REASSIGNED_FAR:
                self.far_assigned.add(int(animal_id))
        chunk = self.frames[self.index[s]: self.index[e] + 1]
        t0 = time.time()

        with torch.inference_mode(), amp_context(self.device):
            matched = self.reidentify(s, ids, first, prompts, seeds) if self.reid else {}
            state = self.predictor.init_state(str(link_chunk(chunk)), offload_video_to_cpu=True)
            tracked = []
            for animal_id in ids:
                if first[animal_id] > s:
                    continue
                if animal_id in prompts:
                    prompt = prompts[animal_id]
                    if "box_xyxy" in prompt:
                        self.predictor.add_new_points_or_box(state, frame_idx=0, obj_id=animal_id, box=prompt["box_xyxy"])
                    else:
                        points = prompt_points(prompt)
                        self.predictor.add_new_points_or_box(state, frame_idx=0, obj_id=animal_id,
                                                             points=points, labels=[1] * len(points))
                    tracked.append(animal_id)
                elif animal_id in seeds and seeds[animal_id].any():
                    self.predictor.add_new_mask(state, frame_idx=0, obj_id=animal_id, mask=seeds[animal_id])
                    tracked.append(animal_id)
                elif animal_id in matched:
                    self.predictor.add_new_points_or_box(state, frame_idx=0, obj_id=animal_id, box=matched[animal_id])
                    tracked.append(animal_id)

            labels = None
            stop_at = None
            if not tracked:
                height, width = np.array(Image.open(chunk[0]).convert("L")).shape
                for path in chunk:
                    labels = np.zeros((height, width), dtype=np.uint8)
                    self.save_frame(frame_number(path), labels, ids)
            else:
                duplicates: set[int] = set()
                for local, obj_ids, logits in self.predictor.propagate_in_video(state):
                    frame = frame_number(chunk[local])
                    allowed = {i for i in obj_ids if first[i] <= frame and i not in duplicates}
                    labels, dropped = label_map(logits, list(obj_ids), allowed,
                                                int(self.tracking["min_visible_area"]),
                                                float(self.tracking["duplicate_max_overlap"]))
                    for lost, kept in dropped:
                        duplicates.add(lost)
                        if self.reid:
                            self.held.add(lost)
                            print(f"\n  frame {frame}: animal {lost} is on the same animal as {kept}; "
                                  f"holding {lost} at its last measured box (inferred_overlap). If this "
                                  f"animal is really {lost}, run --reprompt {frame} {lost} X Y with X Y on it")
                        else:
                            print(f"\n  frame {frame}: animal {lost} is on the same animal as {kept}; "
                                  f"marking {lost} not visible. If this animal is really {lost}, run "
                                  f"--reprompt {frame} {lost} X Y with X Y on it")
                    if self.save_frame(frame, labels, ids):
                        # The mask jumped onto another animal. Stop so the next chunk
                        # is not seeded from that mask.
                        stop_at = frame
                        break
                    if self.redetect_due(frame, s) and self.check_new_animals(frame, labels):
                        stop_at = frame
                        break
            self.predictor.reset_state(state)

        visible = sorted(int(i) for i in np.unique(labels) if i)
        end = stop_at if stop_at is not None else e
        print(f"chunk {s}..{end}: tracked {tracked}, visible at {end}: {visible} ({time.time() - t0:.0f}s)")
        return stop_at, {int(i): labels == i for i in visible}

    def save_frame(self, frame: int, labels: np.ndarray, ids: list[int]) -> bool:
        """Write one frame. True when a mask was dropped and the chunk should restart.

        A row is dropped only when the previous frame was measured, the centre
        jumped farther than drop_step_px, and it landed inside another animal's
        last measured box. The 150 px identity warning is separate and does not
        drop a row. A walker who arrives in small steps is kept. The dropped row
        is lost, its pixels are cleared, and last_measured is not moved.
        """
        rows = rows_for_frame(frame, self.t_seconds(frame), labels, ids)
        restart = False
        if self.reid:
            limit = float(self.tracking.get("drop_step_px", 400))
            dropped = drop_foreign_spots(rows, self.last_measured,
                                         self.previous_measured(frame), limit)
            for animal_id, other in dropped:
                labels[labels == animal_id] = 0
                print(f"  frame {frame}: animal {animal_id} jumped onto animal {other}'s "
                      f"last measured box; not keeping it")
            restart = bool(dropped)
            # A far guess is not a measurement, so it must not update the last measured box.
            rows = [mark_reassigned_far(row) if int(row["animal_id"]) in self.far_assigned
                    and row["position_status"] == MEASURED else row for row in rows]
            update_last_measured(self.last_measured, rows)
            for row in rows:
                if row["position_status"] == MEASURED:
                    self.measured_here[int(row["animal_id"])] = frame
            self.held -= {int(r["animal_id"]) for r in rows if r["position_status"] == MEASURED}
            for animal_id in self.far_assigned:
                self.held.discard(animal_id)
            rows = [hold_suppressed(r, self.last_measured.get(r["animal_id"])) if r["animal_id"] in self.held
                    else r for r in rows]
        Image.fromarray(labels).save(self.paths["masks"] / f"{frame:05d}.png", optimize=True)
        self.rows[frame] = rows
        return restart

    def previous_measured(self, frame: int) -> dict[int, tuple[float, float]]:
        """Centres from the previous frame, and only where that frame was measured."""
        found = {}
        earlier = self.rows.get(frame - 1)
        if earlier:
            for row in earlier:
                if row.get("position_status") == MEASURED and row.get("cx") not in ("", None):
                    found[int(row["animal_id"])] = (float(row["cx"]), float(row["cy"]))
            return found
        if frame == self.numbers[0]:
            return dict(self.carried_measured)
        return found

    # ------------------------------------------------------------- reid mode

    def reidentify(self, s: int, ids: list[int], first: dict[int, int], prompts: dict,
                   seeds: dict[int, np.ndarray]) -> dict[int, list[float]]:
        """At a chunk start, find detector boxes for held or lost IDs. Returns animal_id -> box.

        Every active ID takes part in the matching with its last known box (prompt,
        seed mask or last measurement), so a box on an animal that is already tracked
        cannot be handed to a hidden ID. Only held or lost IDs are re-prompted.
        """
        known: dict[int, list[float]] = {}
        for animal_id in ids:
            if first[animal_id] > s:
                continue
            if animal_id in prompts:
                prompt = prompts[animal_id]
                known[animal_id] = prompt_known_box(prompt)
            elif animal_id in seeds and seeds[animal_id].any():
                ys, xs = np.nonzero(seeds[animal_id])
                known[animal_id] = [float(xs.min()), float(ys.min()), float(xs.max()), float(ys.max())]
            elif animal_id in self.last_measured:
                known[animal_id] = row_box(self.last_measured[animal_id])
        need = [i for i in known if i not in prompts and not (i in seeds and seeds[i].any())]
        if not need:
            return {}
        image = Image.open(self.frames[self.index[s]]).convert("RGB")
        boxes = [b["box_xyxy"] for b in self.get_detector().animals(image)]
        visible = {i: known[i] for i in known if i not in need}
        held = {i: known[i] for i in need}
        limits = {i: self.far_limit(i, s) for i in need}
        near, far, qualified = match_held_boxes(
            boxes, held, visible, limits,
            float(self.tracking["reid_max_dist_px"]), float(self.tracking["reid_min_iou"]))
        self.note_swaps(near, qualified)
        for animal_id in near:
            self.far_assigned.discard(animal_id)
        for animal_id in far:
            self.far_assigned.add(animal_id)
        matched = {i: boxes[index] for i, index in {**near, **far}.items()}
        for animal_id in need:
            state = "held" if animal_id in self.held else "lost"
            if animal_id in far:
                print(f"  frame {s}: {state} animal {animal_id} reassigned_far to detector box "
                      f"{[round(v) for v in matched[animal_id]]} "
                      f"({qualified[animal_id]:.0f} px, limit {limits[animal_id]:.0f} px, "
                      f"missing {self.missing_seconds(animal_id, s):.0f}s)")
            elif animal_id in matched:
                print(f"  frame {s}: {state} animal {animal_id} matched detector box "
                      f"{[round(v) for v in matched[animal_id]]}; tracking it again")
            else:
                print(f"  frame {s}: {state} animal {animal_id}: no detector box matched")
        return matched

    def missing_seconds(self, animal_id: int, frame: int) -> float:
        """How long this animal has gone without a measured row, in seconds."""
        if animal_id in self.measured_here:
            return max(0.0, (frame - self.measured_here[animal_id]) / self.fps)
        base = self.missing_base_s.get(animal_id, 0.0)
        return base + (frame - self.numbers[0]) / self.fps

    def far_limit(self, animal_id: int, frame: int) -> float:
        return far_distance_limit(
            self.missing_seconds(animal_id, frame),
            float(self.tracking["reid_max_dist_px"]),
            float(self.tracking.get("reid_far_growth_px_per_s", 10)),
            float(self.tracking.get("reid_far_max_dist_px", 1000)),
        )

    def note_swaps(self, near: dict[int, int], qualified: dict[int, float]) -> None:
        for pair in far_swap_pairs(qualified, near):
            if pair in self.swap_pairs:
                continue
            self.swap_pairs.add(pair)
            print(f"  warning: animal {pair[0]} and animal {pair[1]} were both far from where "
                  f"they were last seen, so this pair could have swapped")

    def add_box_prompt(self, animals: dict, frame: int, animal_id: int, box: list[float], far: bool) -> None:
        """Point an existing ID at a detector box. Does not create an ID."""
        animals["prompts"] = [p for p in animals["prompts"]
                              if not (int(p["animal_id"]) == animal_id and int(p["frame"]) == frame)]
        animals["prompts"].append({
            "animal_id": animal_id, "frame": frame,
            "box_xyxy": [float(v) for v in box],
            "source": REASSIGNED_FAR if far else "reid",
        })
        rounded = [round(v) for v in box]
        if far:
            self.far_assigned.add(animal_id)
            print(f"  frame {frame}: animal {animal_id} reassigned_far to detector box {rounded}")
        else:
            self.far_assigned.discard(animal_id)
            print(f"  frame {frame}: animal {animal_id} matched detector box {rounded}; tracking it again")

    def get_detector(self) -> Detector:
        if self.detector is None:
            print("loading the detector ...")
            self.detector = Detector(self.config)
        return self.detector

    # ---------------------------------------------------------- re-detection

    def redetect_due(self, frame: int, chunk_start: int) -> bool:
        every = int(self.tracking["redetect_every"])
        return (not self.args.no_redetect and every > 0 and frame != chunk_start and frame % every == 0)

    def drop_stale_candidates(self, start: int) -> None:
        candidates = load_candidates(self.paths["candidates"])
        candidates["candidates"] = [c for c in candidates["candidates"]
                                    if c["status"] != "pending" or c["frame"] < start]
        save_candidates(self.paths["candidates"], candidates)

    def try_reassign(self, frame: int, labels: np.ndarray, tracked: dict[int, list[float]],
                     detections: list[dict]) -> bool:
        """Give a free detector box to a held or lost ID. True if the chunk should restart.

        Does not create an animal ID. A box whose centre is already on a visible
        mask is left for that animal.
        """
        if not self.reid or not self.last_measured:
            return False
        held = {}
        limits = {}
        for animal_id, last in self.last_measured.items():
            if animal_id in tracked:
                continue
            held[animal_id] = row_box(last)
            limits[animal_id] = self.far_limit(animal_id, frame)
        if not held:
            return False
        boxes = []
        for det in detections:
            b = det["box_xyxy"]
            cx, cy = int((b[0] + b[2]) / 2), int((b[1] + b[3]) / 2)
            cy = min(max(cy, 0), labels.shape[0] - 1)
            cx = min(max(cx, 0), labels.shape[1] - 1)
            if labels[cy, cx]:
                continue
            boxes.append(b)
        near, far, qualified = match_held_boxes(
            boxes, held, tracked, limits,
            float(self.tracking["reid_max_dist_px"]), float(self.tracking["reid_min_iou"]))
        self.note_swaps(near, qualified)
        if not near and not far:
            return False
        animals = load_animals(self.paths["animals"])
        for animal_id, index in near.items():
            self.add_box_prompt(animals, frame, animal_id, boxes[index], far=False)
        for animal_id, index in far.items():
            self.add_box_prompt(animals, frame, animal_id, boxes[index], far=True)
        save_animals(self.paths["animals"], animals)
        return True

    def check_new_animals(self, frame: int, labels: np.ndarray) -> bool:
        """Propose detector boxes away from every tracked animal. True if one was accepted now."""
        if self.detector is None:
            print("loading the detector for re-detection ...")
            self.detector = Detector(self.config)
        image = Image.open(self.frames[self.index[frame]]).convert("RGB")
        tracked = mask_boxes(labels)
        detections = self.detector.animals(image)
        # Held or lost IDs get a chance at these boxes before they are offered as new animals.
        if self.try_reassign(frame, labels, tracked, detections):
            return True
        candidates = load_candidates(self.paths["candidates"])
        known = candidates["candidates"]
        max_iou = float(self.tracking["candidate_max_iou"])
        found = []
        for box in detections:
            b = box["box_xyxy"]
            cx, cy = int((b[0] + b[2]) / 2), int((b[1] + b[3]) / 2)
            if labels[min(cy, labels.shape[0] - 1), min(cx, labels.shape[1] - 1)]:
                continue
            if any(box_iou(b, t) >= max_iou for t in tracked.values()):
                continue
            if any(box_iou(b, c["box_xyxy"]) > 0.5 and (c["status"] == "rejected" or c["status"] == "pending")
                   for c in known):
                continue
            candidate = {"candidate_id": f"f{frame:05d}_{len(found) + 1}", "frame": frame,
                         "box_xyxy": b, "score": box["score"], "status": "pending", "animal_id": None}
            found.append(candidate)
        # LONG RUN: a non-interactive terminal must not leave these boxes pending.
        if found and not sys.stdin.isatty():
            print("This terminal is not interactive, so these detector boxes were not left pending:")
            for c in found:
                print(f"  frame {c['frame']}, score {c['score']:.2f}, "
                      f"box {[round(v) for v in c['box_xyxy']]}")
            raise SystemExit("Run the same command in a terminal so you can accept or reject each box.")
        known.extend(found)
        save_candidates(self.paths["candidates"], candidates)
        for c in found:
            print(f"  candidate {c['candidate_id']}: frame {frame}, score {c['score']:.2f}, "
                  f"box {[round(v) for v in c['box_xyxy']]}")
        if not found or not self.interactive:
            return False
        return self.ask(found)

    def ask(self, found: list[dict]) -> bool:
        from review import candidate_crop, decide

        animals = load_animals(self.paths["animals"])
        candidates = load_candidates(self.paths["candidates"])
        crops = self.paths["review_dir"] / "candidates"
        crops.mkdir(parents=True, exist_ok=True)
        accepted = False
        for c in found:
            image_path = candidate_crop(self.config, c, crops / f"{c['candidate_id']}.jpg")
            print(f"  image: {image_path}")
            answer = input(f"  [n] new animal, [r] reject, existing id {animal_ids(animals)}, "
                           f"or Enter to leave pending: ").strip().lower()
            if answer == "n" or answer.isdigit():
                decide(candidates, animals, c["candidate_id"], True, int(answer) if answer.isdigit() else None)
                accepted = True
            elif answer == "r":
                decide(candidates, animals, c["candidate_id"], False, None)
        save_candidates(self.paths["candidates"], candidates)
        save_animals(self.paths["animals"], animals)
        return accepted

    # --------------------------------------------------------------- output

    def write_tracks(self) -> None:
        ids = animal_ids(load_animals(self.paths["animals"]))
        path = self.paths["tracks"]
        path.parent.mkdir(parents=True, exist_ok=True)
        with path.open("w", newline="") as handle:
            writer = csv.DictWriter(handle, fieldnames=COLUMNS)
            writer.writeheader()
            for frame in sorted(self.rows):
                by_id = {int(r["animal_id"]): r for r in self.rows[frame]}
                for animal_id in ids:
                    writer.writerow(by_id.get(animal_id) or {
                        "frame": frame, "t_seconds": self.t_seconds(frame), "animal_id": animal_id,
                        "cx": "", "cy": "", "area": 0, "x0": "", "y0": "", "x1": "", "y1": "", "visible": 0,
                        "position_status": "lost"})
        print(f"wrote {path} ({len(self.rows)} frames x {len(ids)} animals)")
        if self.reid:
            saved = write_last_measured(path.parent, self.last_measured)
            print(f"wrote {saved.name} for the next segment "
                  f"({sorted(self.last_measured)})")

    def write_reid_flags(self) -> None:
        """Pairs that could have swapped. Empty when reid did not see that case."""
        if not self.reid:
            return
        path = self.paths["tracks"].parent / "reid_flags.json"
        payload = {"swap_pairs": [list(pair) for pair in sorted(self.swap_pairs)]}
        path.write_text(json.dumps(payload, indent=2) + "\n")

    def write_overlays(self, start: int) -> None:
        out = self.paths["overlays"]
        out.mkdir(parents=True, exist_ok=True)
        for frame in self.numbers[self.index[start]:]:
            draw_tracks(self.frames[self.index[frame]], self.paths["masks"] / f"{frame:05d}.png", frame,
                        self.t_seconds(frame)).save(out / f"{frame:05d}.jpg", quality=85)
        strip_frames = self.args.strip or [int(n) for n in np.linspace(self.numbers[0], self.numbers[-1], 7)]
        strip_frames = [min(self.numbers, key=lambda n: abs(n - f)) for f in strip_frames]
        tiles = [Image.open(out / f"{f:05d}.jpg").resize((640, 360)) for f in strip_frames]
        cols = min(4, len(tiles))
        rows = (len(tiles) + cols - 1) // cols
        strip = Image.new("RGB", (640 * cols, 360 * rows), (20, 20, 20))
        for i, tile in enumerate(tiles):
            strip.paste(tile, ((i % cols) * 640, (i // cols) * 360))
        strip_path = self.paths["tracks"].parent / "track_strip.jpg"
        strip.save(strip_path, quality=88)
        print(f"wrote overlays to {out} and strip {strip_path} (frames {strip_frames})")


def draw_tracks(frame_path: Path, mask_path: Path, frame: int, t_seconds: float) -> Image.Image:
    image = Image.open(frame_path).convert("RGB")
    labels = np.array(Image.open(mask_path))
    pixels = np.array(image, dtype=np.float32)
    for animal_id in np.unique(labels):
        if animal_id:
            color = np.array(PALETTE[(int(animal_id) - 1) % len(PALETTE)], dtype=np.float32)
            region = labels == animal_id
            pixels[region] = pixels[region] * 0.45 + color * 0.55
    canvas = Image.fromarray(pixels.astype(np.uint8))
    draw = ImageDraw.Draw(canvas)
    try:
        font = ImageFont.load_default(size=40)
    except TypeError:
        font = ImageFont.load_default()
    for animal_id, box in mask_boxes(labels).items():
        color = PALETTE[(animal_id - 1) % len(PALETTE)]
        draw.rectangle(box, outline=color, width=4)
        draw.text((box[0], max(0, box[1] - 46)), f"ID {animal_id}", fill=color, font=font,
                  stroke_width=3, stroke_fill=(0, 0, 0))
    draw.text((20, 1010), f"frame {frame}   t = {t_seconds:g} s", fill=(255, 255, 255), font=font,
              stroke_width=3, stroke_fill=(0, 0, 0))
    return canvas


def main() -> None:
    Run(parse_args()).run()


if __name__ == "__main__":
    main()
