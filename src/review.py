"""Confirm which animals to track.

first-frame: show the detector's animal boxes on the first frame. Click inside a
    box to delete it, click anywhere else to add a missed animal at that point,
    right-click to undo the last added point, then close the window to save.
    Each confirmed animal gets a stable animal_id in animals.json.

candidates: walk through boxes that re-detection found away from every tracked
    animal. Accept one as a new animal, assign it to an existing animal_id (an
    animal coming back into view), or reject it.

Both have flag-only forms for terminals or Colab without a window.
"""

from __future__ import annotations

import argparse
import sys
from pathlib import Path

from PIL import Image, ImageDraw, ImageFont

from animals_io import (
    animal_ids, load_animals, load_candidates, next_animal_id, review_paths,
    save_animals, save_candidates,
)
from reid import add_manual_seed_prompt
from detect import ROOT, Detector, frame_number, list_frames, load_config

BOX_COLOR = (80, 220, 120)
DELETED_COLOR = (255, 70, 70)
CLICK_COLOR = (255, 220, 60)


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--config", type=Path, default=ROOT / "config.yaml", help="Path to config.yaml.")
    parser.add_argument(
        "--work-dir", type=Path,
        help="Keep review files under DIR/review instead of tracking.review_dir (for test runs).",
    )
    sub = parser.add_subparsers(dest="command", required=True)

    first = sub.add_parser("first-frame", help="Confirm animals on the first frame.")
    first.add_argument("--delete", type=int, nargs="+", default=[], metavar="BOX",
                       help="Box numbers to delete, as printed and drawn on the review image.")
    first.add_argument("--add", type=float, nargs=2, action="append", default=[], metavar=("X", "Y"),
                       help="Add a missed animal by a click at pixel X Y. Repeat for more.")
    first.add_argument("--no-gui", action="store_true", help="Use only --delete and --add, no window.")
    first.add_argument("--force", action="store_true",
                       help="Overwrite an existing animals.json. This renumbers animals; tracks must be re-run.")

    click = sub.add_parser("click", help="Click one existing animal on the first frame.")
    click.add_argument("--animal", type=int, required=True, help="Existing animal ID to seed.")
    click.add_argument("--points", type=float, nargs=2, action="append", default=[], metavar=("X", "Y"),
                       help="Click at pixel X Y. Repeat for the head and the shell. No window.")
    click.add_argument("--no-gui", action="store_true", help="Use only --points, no window.")

    cand = sub.add_parser("candidates", help="Accept or reject re-detection candidates.")
    cand.add_argument("--accept", nargs="+", default=[], metavar="CANDIDATE_ID",
                      help="Accept as new animals (or as --as ID).")
    cand.add_argument("--as", dest="as_id", type=int,
                      help="With one --accept: give the candidate this existing animal_id.")
    cand.add_argument("--reject", nargs="+", default=[], metavar="CANDIDATE_ID", help="Reject these candidates.")
    cand.add_argument("--list", action="store_true", help="Print candidates and exit.")
    return parser.parse_args()


def font(size: int = 26):
    try:
        return ImageFont.load_default(size=size)
    except TypeError:
        return ImageFont.load_default()


def draw_review(image: Image.Image, boxes: list[dict], deleted: set[int], clicks: list[tuple[float, float]]) -> Image.Image:
    canvas = image.copy()
    draw = ImageDraw.Draw(canvas)
    for number, box in enumerate(boxes, start=1):
        x0, y0, x1, y1 = box["box_xyxy"]
        color = DELETED_COLOR if number in deleted else BOX_COLOR
        draw.rectangle([x0, y0, x1, y1], outline=color, width=5)
        tag = f"box {number}  {box['score']:.2f}" + ("  DELETED" if number in deleted else "")
        draw.text((x0 + 4, max(0, y0 - 30)), tag, fill=color, font=font())
    for index, (x, y) in enumerate(clicks, start=1):
        draw.ellipse([x - 12, y - 12, x + 12, y + 12], outline=CLICK_COLOR, width=5)
        draw.text((x + 16, y - 14), f"click {index}", fill=CLICK_COLOR, font=font())
    return canvas


def first_frame_boxes(config: dict, frame_path: Path) -> list[dict]:
    print(f"running the detector on {frame_path.name} ...")
    detector = Detector(config)
    boxes = detector.animals(Image.open(frame_path).convert("RGB"))
    for number, box in enumerate(boxes, start=1):
        print(f"  box {number}: {box['label']} {box['score']:.2f} at {[round(v) for v in box['box_xyxy']]}")
    if not boxes:
        print("  no animal boxes; add animals by clicking")
    return boxes


def gui_first_frame(image: Image.Image, boxes: list[dict]) -> tuple[set[int], list[tuple[float, float]]]:
    import matplotlib.pyplot as plt

    deleted: set[int] = set()
    clicks: list[tuple[float, float]] = []
    fig, ax = plt.subplots(figsize=(14, 8))
    fig.canvas.manager.set_window_title("Frame 1 review")

    def redraw() -> None:
        ax.clear()
        ax.imshow(draw_review(image, boxes, deleted, clicks))
        ax.set_title("Left-click a box to delete or restore it. Left-click elsewhere to add an animal. "
                     "Right-click undoes the last added point. Close the window to save.", fontsize=10)
        ax.axis("off")
        fig.canvas.draw_idle()

    def on_click(event) -> None:
        if event.inaxes is not ax or event.xdata is None:
            return
        x, y = float(event.xdata), float(event.ydata)
        if event.button == 3:
            if clicks:
                clicks.pop()
        else:
            hit = [n for n, b in enumerate(boxes, start=1)
                   if b["box_xyxy"][0] <= x <= b["box_xyxy"][2] and b["box_xyxy"][1] <= y <= b["box_xyxy"][3]]
            if hit:
                deleted.symmetric_difference_update({hit[0]})
            else:
                clicks.append((round(x, 1), round(y, 1)))
        redraw()

    fig.canvas.mpl_connect("button_press_event", on_click)
    redraw()
    plt.show()
    return deleted, clicks


def gui_clicks(image: Image.Image, animal_id: int) -> list[tuple[float, float]]:
    """Same gestures as the frame-1 review: left-click adds, right-click undoes, close saves.

    Every click belongs to this one animal. Closing does not create a new ID.
    """
    import matplotlib.pyplot as plt

    clicks: list[tuple[float, float]] = []
    fig, ax = plt.subplots(figsize=(14, 8))
    fig.canvas.manager.set_window_title(f"Click animal {animal_id}")

    def redraw() -> None:
        ax.clear()
        ax.imshow(draw_review(image, [], set(), clicks))
        ax.set_title(f"Animal {animal_id}. Left-click the head and the shell. "
                     "Right-click undoes the last point. Close the window to save.", fontsize=10)
        ax.axis("off")
        fig.canvas.draw_idle()

    def on_click(event) -> None:
        if event.inaxes is not ax or event.xdata is None:
            return
        if event.button == 3:
            if clicks:
                clicks.pop()
        else:
            clicks.append((round(float(event.xdata), 1), round(float(event.ydata), 1)))
        redraw()

    fig.canvas.mpl_connect("button_press_event", on_click)
    redraw()
    plt.show()
    return clicks


def run_click(args: argparse.Namespace, config: dict, paths: dict[str, Path]) -> None:
    if not paths["animals"].exists():
        raise SystemExit(f"No {paths['animals']}. The animal IDs have to exist before a manual seed.")
    animals = load_animals(paths["animals"])
    frame_path = list_frames(config["frames_dir"])[0]
    frame = frame_number(frame_path)
    image = Image.open(frame_path).convert("RGB")
    if args.no_gui or args.points:
        clicks = [tuple(point) for point in args.points]
    else:
        print(f"Click animal {args.animal} on {frame_path.name}. "
              "Left-click the head and the shell. Right-click undoes. Close the window to save.",
              flush=True)
        clicks = gui_clicks(image, args.animal)
    try:
        animals = add_manual_seed_prompt(animals, args.animal, frame, clicks)
    except ValueError as exc:
        raise SystemExit(str(exc)) from exc
    save_animals(paths["animals"], animals)
    marked = draw_review(image, [], set(), clicks)
    paths["review_dir"].mkdir(parents=True, exist_ok=True)
    marked.save(paths["review_dir"] / f"frame_{frame:05d}_animal_{args.animal}.jpg", quality=90)
    print(f"saved {len(clicks)} clicks for animal {args.animal} on frame {frame}")
    for x, y in clicks:
        print(f"  ({x:.0f}, {y:.0f})")


def run_first_frame(args: argparse.Namespace, config: dict, paths: dict[str, Path]) -> None:
    if paths["animals"].exists() and not args.force:
        raise SystemExit(
            f"{paths['animals']} already exists, so animal IDs are already assigned. "
            "Use --force to start over (then re-run track.py from the first frame), "
            "or use track.py --reprompt to correct one animal."
        )
    frame_path = list_frames(config["frames_dir"])[0]
    frame = frame_number(frame_path)
    image = Image.open(frame_path).convert("RGB")
    boxes = first_frame_boxes(config, frame_path)

    paths["review_dir"].mkdir(parents=True, exist_ok=True)
    preview = paths["review_dir"] / f"frame_{frame:05d}_boxes.jpg"
    draw_review(image, boxes, set(), []).save(preview, quality=90)
    print(f"review image with box numbers: {preview}")

    if args.no_gui or args.delete or args.add:
        bad = [n for n in args.delete if not 1 <= n <= len(boxes)]
        if bad:
            raise SystemExit(f"No such box numbers: {bad}")
        deleted, clicks = set(args.delete), [tuple(xy) for xy in args.add]
    else:
        deleted, clicks = gui_first_frame(image, boxes)

    prompts = []
    animal_id = 1
    for number, box in enumerate(boxes, start=1):
        if number in deleted:
            continue
        prompts.append({"animal_id": animal_id, "frame": frame, "box_xyxy": box["box_xyxy"],
                        "score": box["score"], "source": "detector"})
        animal_id += 1
    for x, y in clicks:
        prompts.append({"animal_id": animal_id, "frame": frame, "point_xy": [x, y], "source": "click"})
        animal_id += 1
    if not prompts:
        raise SystemExit("No animals confirmed; nothing saved.")

    save_animals(paths["animals"], {"prompts": prompts})
    confirmed = draw_review(image, boxes, deleted, clicks)
    confirmed.save(paths["review_dir"] / f"frame_{frame:05d}_confirmed.jpg", quality=90)
    print(f"saved {len(prompts)} animals to {paths['animals']}")
    for item in prompts:
        where = item.get("box_xyxy") or item.get("point_xy")
        print(f"  animal {item['animal_id']}: {item['source']} {[round(v) for v in where]}")


def candidate_crop(config: dict, candidate: dict, out_path: Path) -> Path:
    frames = {frame_number(p): p for p in list_frames(config["frames_dir"])}
    image = Image.open(frames[candidate["frame"]]).convert("RGB")
    canvas = image.copy()
    draw = ImageDraw.Draw(canvas)
    x0, y0, x1, y1 = candidate["box_xyxy"]
    draw.rectangle([x0, y0, x1, y1], outline=CLICK_COLOR, width=6)
    draw.text((x0 + 4, max(0, y0 - 32)), f"{candidate['candidate_id']}  {candidate['score']:.2f}",
              fill=CLICK_COLOR, font=font(28))
    canvas.save(out_path, quality=88)
    return out_path


def decide(candidates: dict, animals: dict, candidate_id: str, accept: bool, as_id: int | None) -> None:
    match = [c for c in candidates["candidates"] if c["candidate_id"] == candidate_id]
    if not match:
        raise SystemExit(f"No candidate {candidate_id}")
    candidate = match[0]
    if not accept:
        candidate["status"] = "rejected"
        print(f"{candidate_id}: rejected")
        return
    if as_id is not None and as_id not in animal_ids(animals):
        raise SystemExit(f"animal_id {as_id} does not exist; known: {animal_ids(animals)}")
    animal_id = as_id if as_id is not None else next_animal_id(animals)
    candidate["status"] = "accepted"
    candidate["animal_id"] = animal_id
    animals["prompts"] = [p for p in animals["prompts"]
                          if not (p["animal_id"] == animal_id and p["frame"] == candidate["frame"])]
    animals["prompts"].append({"animal_id": animal_id, "frame": candidate["frame"],
                               "box_xyxy": candidate["box_xyxy"], "score": candidate["score"],
                               "source": f"candidate {candidate_id}"})
    print(f"{candidate_id}: accepted as animal {animal_id} from frame {candidate['frame']}")


def run_candidates(args: argparse.Namespace, config: dict, paths: dict[str, Path]) -> None:
    candidates = load_candidates(paths["candidates"])
    animals = load_animals(paths["animals"])
    if not animals["prompts"]:
        raise SystemExit(f"No {paths['animals']}; run review.py first-frame first.")
    pending = [c for c in candidates["candidates"] if c["status"] == "pending"]

    if args.list or not (args.accept or args.reject or sys.stdin.isatty()):
        for c in candidates["candidates"]:
            print(f"{c['candidate_id']}: frame {c['frame']} score {c['score']:.2f} "
                  f"box {[round(v) for v in c['box_xyxy']]} {c['status']}"
                  + (f" -> animal {c['animal_id']}" if c.get("animal_id") else ""))
        if not candidates["candidates"]:
            print("no candidates")
        return

    if args.as_id is not None and len(args.accept) != 1:
        raise SystemExit("--as works with exactly one --accept")
    if args.accept or args.reject:
        for candidate_id in args.accept:
            decide(candidates, animals, candidate_id, True, args.as_id)
        for candidate_id in args.reject:
            decide(candidates, animals, candidate_id, False, None)
    else:
        crops = paths["review_dir"] / "candidates"
        crops.mkdir(parents=True, exist_ok=True)
        for c in pending:
            image_path = candidate_crop(config, c, crops / f"{c['candidate_id']}.jpg")
            print(f"\n{c['candidate_id']}: frame {c['frame']} score {c['score']:.2f}  image: {image_path}")
            answer = input(f"  [n] new animal, [r] reject, or an existing id {animal_ids(animals)}: ").strip().lower()
            if answer == "n":
                decide(candidates, animals, c["candidate_id"], True, None)
            elif answer.isdigit():
                decide(candidates, animals, c["candidate_id"], True, int(answer))
            elif answer == "r":
                decide(candidates, animals, c["candidate_id"], False, None)
            else:
                print("  left pending")

    save_candidates(paths["candidates"], candidates)
    save_animals(paths["animals"], animals)
    accepted = sorted({c["frame"] for c in candidates["candidates"] if c["status"] == "accepted"})
    if accepted:
        print(f"\nre-run tracking from the earliest accepted frame, e.g. "
              f"python src/track.py --start {accepted[0]}")


def main() -> None:
    args = parse_args()
    config = load_config(args.config)
    paths = review_paths(config, args.work_dir)
    if args.command == "first-frame":
        run_first_frame(args, config, paths)
    elif args.command == "click":
        run_click(args, config, paths)
    else:
        run_candidates(args, config, paths)


if __name__ == "__main__":
    main()
