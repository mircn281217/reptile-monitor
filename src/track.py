"""Track each confirmed animal through the clip with SAM 2 (pretrained, no training).

Reads animals.json from review.py. Processes the clip in chunks: each chunk is a
fresh SAM 2 session seeded with the last masks of the previous chunk, so animal
IDs carry across. Any frame with a prompt in animals.json (an accepted candidate
or a --reprompt click) starts a new chunk.

Every `redetect_every` frames the detector runs again. A tortoise box that
overlaps no tracked animal becomes a candidate. In a terminal you are asked to
accept or reject it on the spot; otherwise it is saved as pending for
`review.py candidates`.

If two IDs land on one animal (tracking.duplicate_max_overlap), overlap_mode
decides what happens. "drop" marks the weaker ID not visible (lost) for the rest
of the chunk. "reid" (src/reid.py) instead holds the weaker ID at its last
measured box as inferred_overlap, and at each chunk start matches detector
boxes to IDs that are held or lost (reid_min_iou, reid_max_dist_px) and
re-prompts SAM 2 with the matched box.

Writes tracks.csv (frame, t_seconds, animal_id, cx, cy, area, x0, y0, x1, y1,
visible, position_status), one PNG mask per frame (pixel value = animal_id),
overlay images, and an overlay strip. position_status is "measured" (the mask
saw the animal), "inferred_overlap" (reid mode only) or "lost".
"""

from __future__ import annotations

import argparse
import contextlib
import csv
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
from reid import INFERRED_OVERLAP, hold_suppressed, match_boxes, row_box, update_last_measured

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
            self.held = {int(r["animal_id"]) for r in self.rows[max(self.rows)]
                         if r["position_status"] == INFERRED_OVERLAP}
        labels = np.array(Image.open(mask_path))
        return {int(i): labels == i for i in np.unique(labels) if i}

    # ------------------------------------------------------------- tracking

    def run(self) -> None:
        if not self.paths["animals"].exists():
            raise SystemExit(f"No {self.paths['animals']}. Run: python src/review.py first-frame")
        start = self.apply_reprompt() if self.args.reprompt else (self.args.start or self.numbers[0])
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
        self.write_overlays(start)

    def run_chunk(self, s: int, e: int, seeds: dict[int, np.ndarray], animals: dict):
        first = first_frames(animals)
        ids = animal_ids(animals)
        prompts = {p["animal_id"]: p for p in animals["prompts"] if p["frame"] == s}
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
                        self.predictor.add_new_points_or_box(state, frame_idx=0, obj_id=animal_id,
                                                             points=[prompt["point_xy"]], labels=[1])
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
                    self.save_frame(frame, labels, ids)
                    if self.redetect_due(frame, s) and self.check_new_animals(frame, labels):
                        stop_at = frame
                        break
            self.predictor.reset_state(state)

        visible = sorted(int(i) for i in np.unique(labels) if i)
        end = stop_at if stop_at is not None else e
        print(f"chunk {s}..{end}: tracked {tracked}, visible at {end}: {visible} ({time.time() - t0:.0f}s)")
        return stop_at, {int(i): labels == i for i in visible}

    def save_frame(self, frame: int, labels: np.ndarray, ids: list[int]) -> None:
        Image.fromarray(labels).save(self.paths["masks"] / f"{frame:05d}.png", optimize=True)
        rows = rows_for_frame(frame, self.t_seconds(frame), labels, ids)
        if self.reid:
            update_last_measured(self.last_measured, rows)
            self.held -= {r["animal_id"] for r in rows if r["position_status"] == "measured"}
            rows = [hold_suppressed(r, self.last_measured.get(r["animal_id"])) if r["animal_id"] in self.held
                    else r for r in rows]
        self.rows[frame] = rows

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
                known[animal_id] = prompt.get("box_xyxy") or prompt["point_xy"] * 2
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
        pairs = match_boxes(boxes, known, float(self.tracking["reid_min_iou"]),
                            float(self.tracking["reid_max_dist_px"]))
        matched = {i: boxes[pairs[i]] for i in need if i in pairs}
        for animal_id in need:
            state = "held" if animal_id in self.held else "lost"
            if animal_id in matched:
                print(f"  frame {s}: {state} animal {animal_id} matched detector box "
                      f"{[round(v) for v in matched[animal_id]]}; tracking it again")
            else:
                print(f"  frame {s}: {state} animal {animal_id}: no detector box matched")
        return matched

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

    def check_new_animals(self, frame: int, labels: np.ndarray) -> bool:
        """Propose detector boxes away from every tracked animal. True if one was accepted now."""
        if self.detector is None:
            print("loading the detector for re-detection ...")
            self.detector = Detector(self.config)
        image = Image.open(self.frames[self.index[frame]]).convert("RGB")
        tracked = mask_boxes(labels)
        candidates = load_candidates(self.paths["candidates"])
        known = candidates["candidates"]
        max_iou = float(self.tracking["candidate_max_iou"])
        found = []
        for box in self.detector.animals(image):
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
            known.append(candidate)
            found.append(candidate)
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
