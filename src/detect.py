"""Find animals and enclosure objects with a pretrained Grounding DINO model.

No training. Reads config.yaml, writes detections and overlay images.
"""

from __future__ import annotations

import argparse
import json
import statistics
from pathlib import Path

import torch
import yaml
from PIL import Image, ImageDraw, ImageFont
from transformers import AutoModelForZeroShotObjectDetection, AutoProcessor

ROOT = Path(__file__).resolve().parents[1]

COLORS = {
    "tortoise": (80, 220, 120),
    "heat lamp": (255, 90, 60),
    "water dish": (70, 170, 255),
}
DEFAULT_COLOR = (255, 220, 60)


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description=(
            "Detect animals and enclosure objects in sampled frames with "
            "Grounding DINO. Writes out/detections.json and out/overlays/."
        )
    )
    parser.add_argument(
        "--config",
        type=Path,
        default=ROOT / "config.yaml",
        help="Path to config.yaml (default: %(default)s).",
    )
    parser.add_argument(
        "--frames",
        type=int,
        nargs="+",
        metavar="N",
        help="Frame numbers to run, for example 1 30. Default: the first frame plus every Nth.",
    )
    parser.add_argument(
        "--model-size",
        help="Override model_size from config.yaml, for example tiny or base.",
    )
    parser.add_argument(
        "--animal-prompts",
        nargs="+",
        metavar="PROMPT",
        help="Replace animal_prompts for this run, for example turtle. Other prompts stay.",
    )
    parser.add_argument(
        "--out-dir",
        type=Path,
        help="Write detections.json and overlays/ here instead of the config paths.",
    )
    return parser.parse_args()


def load_config(path: Path) -> dict:
    with path.open() as handle:
        config = yaml.safe_load(handle)
    root = path.resolve().parent
    for key in ("frames_dir", "detections_path", "overlays_dir"):
        config[key] = (root / config[key]).resolve()
    tracking = config.get("tracking", {})
    for key in ("sam2_checkpoint", "review_dir", "tracks_path", "masks_dir", "track_overlays_dir"):
        if key in tracking:
            tracking[key] = (root / tracking[key]).resolve()
    species = config.get("species")
    config["fps"] = config.get("species_fps", {}).get(species, config["default_fps"])
    return config


def apply_overrides(config: dict, args: argparse.Namespace) -> None:
    if args.model_size:
        config["model_size"] = args.model_size
    if args.animal_prompts:
        old_animals = {str(prompt).lower() for prompt in config["animal_prompts"]}
        new_animals = [prompt.lower() for prompt in args.animal_prompts]
        others = [str(p).lower() for p in config["prompts"] if str(p).lower() not in old_animals]
        config["animal_prompts"] = new_animals
        config["prompts"] = new_animals + [p for p in others if p not in new_animals]
    if args.out_dir:
        out_dir = args.out_dir.resolve()
        config["detections_path"] = out_dir / "detections.json"
        config["overlays_dir"] = out_dir / "overlays"


def pick_device() -> torch.device:
    if torch.cuda.is_available():
        return torch.device("cuda")
    mps = getattr(torch.backends, "mps", None)
    if mps is not None and mps.is_available():
        return torch.device("mps")
    return torch.device("cpu")


def frame_number(path: Path) -> int:
    return int(path.stem)


def list_frames(frames_dir: Path) -> list[Path]:
    frames = sorted(frames_dir.glob("*.jpg"), key=frame_number)
    if not frames:
        raise SystemExit(f"No JPEG frames in {frames_dir}")
    return frames


def select_frames(frames: list[Path], every_n: int, only: list[int] | None) -> list[Path]:
    by_number = {frame_number(path): path for path in frames}
    if only:
        missing = [number for number in only if number not in by_number]
        if missing:
            raise SystemExit(f"Frame numbers not on disk: {missing}")
        return [by_number[number] for number in only]
    first = frame_number(frames[0])
    chosen = [
        path
        for path in frames
        if frame_number(path) == first or frame_number(path) % every_n == 0
    ]
    return chosen


def canonical_label(raw: str, prompts: list[str]) -> str:
    cleaned = raw.lower().strip().strip(".")
    if cleaned.startswith("a "):
        cleaned = cleaned[2:].strip()
    for prompt in sorted(prompts, key=len, reverse=True):
        if prompt in cleaned or cleaned in prompt:
            return prompt
    return cleaned


def detect_frame(
    image: Image.Image,
    prompts: list[str],
    processor,
    model,
    device: torch.device,
    box_threshold: float,
    text_threshold: float,
) -> list[dict]:
    # Docs: text is a list of label lists, one list per image.
    inputs = processor(images=image, text=[prompts], return_tensors="pt").to(device)
    with torch.inference_mode():
        outputs = model(**inputs)
    results = processor.post_process_grounded_object_detection(
        outputs,
        inputs.input_ids,
        threshold=box_threshold,
        text_threshold=text_threshold,
        target_sizes=[(image.height, image.width)],
    )[0]
    # `labels` is deprecated and warns; string names are in `text_labels`.
    raw_labels = results["text_labels"] if "text_labels" in results else results["labels"]
    detections = []
    for box, score, raw_label in zip(results["boxes"], results["scores"], raw_labels):
        x0, y0, x1, y1 = (round(float(value), 2) for value in box.tolist())
        detections.append(
            {
                "label": canonical_label(str(raw_label), prompts),
                "score": round(float(score), 4),
                "box_xyxy": [x0, y0, x1, y1],
            }
        )
    detections.sort(key=lambda item: item["score"], reverse=True)
    return detections


class Detector:
    """Grounding DINO loaded once, for scripts that detect on single frames."""

    def __init__(self, config: dict) -> None:
        self.prompts = [str(prompt).lower() for prompt in config["prompts"]]
        self.animal_prompts = {str(prompt).lower() for prompt in config["animal_prompts"]}
        self.box_threshold = float(config["box_threshold"])
        self.text_threshold = float(config["text_threshold"])
        model_id = config["models"][config["model_size"]]
        self.device = pick_device()
        self.processor = AutoProcessor.from_pretrained(model_id)
        self.model = AutoModelForZeroShotObjectDetection.from_pretrained(model_id).to(self.device)
        self.model.eval()

    def animals(self, image: Image.Image) -> list[dict]:
        try:
            detections = detect_frame(
                image, self.prompts, self.processor, self.model, self.device,
                self.box_threshold, self.text_threshold,
            )
        except RuntimeError:
            if self.device.type == "cpu":
                raise
            self.device = torch.device("cpu")
            self.model = self.model.to(self.device)
            return self.animals(image)
        return [item for item in detections if item["label"] in self.animal_prompts]


def draw_overlay(image: Image.Image, detections: list[dict], frame: int) -> Image.Image:
    canvas = image.copy()
    draw = ImageDraw.Draw(canvas)
    try:
        font = ImageFont.load_default(size=22)
    except TypeError:
        font = ImageFont.load_default()
    for detection in detections:
        x0, y0, x1, y1 = detection["box_xyxy"]
        color = COLORS.get(detection["label"], DEFAULT_COLOR)
        draw.rectangle([x0, y0, x1, y1], outline=color, width=4)
        caption = f"{detection['label']} {detection['score']:.2f}"
        left, top, right, bottom = draw.textbbox((0, 0), caption, font=font)
        text_w, text_h = right - left, bottom - top
        text_y = y0 - text_h - 6
        if text_y < 0:
            text_y = y0 + 4
        draw.rectangle([x0, text_y, x0 + text_w + 8, text_y + text_h + 4], fill=color)
        draw.text((x0 + 4, text_y), caption, fill=(0, 0, 0), font=font)
    stamp = f"frame {frame}"
    draw.rectangle([12, 12, 160, 44], fill=(0, 0, 0))
    draw.text((20, 16), stamp, fill=(255, 255, 255), font=font)
    return canvas


def summarize(frames: list[dict], animal_prompts: list[str], prompts: list[str]) -> None:
    animal_set = set(animal_prompts)
    counts = []
    by_prompt: dict[str, list[float]] = {prompt: [] for prompt in prompts}
    for frame in frames:
        animals = [item for item in frame["detections"] if item["label"] in animal_set]
        counts.append(len(animals))
        for item in frame["detections"]:
            by_prompt.setdefault(item["label"], []).append(item["score"])

    print(f"frames scored: {len(frames)}")
    if counts:
        print(f"animals per frame: {counts}  median {statistics.median(counts):.1f}")
    else:
        print("animals per frame: none")

    print("score distribution by prompt:")
    ranking = []
    for prompt, scores in by_prompt.items():
        if not scores:
            print(f"  {prompt}: 0 detections")
            ranking.append((0, 0.0, prompt))
            continue
        print(
            f"  {prompt}: {len(scores)} detections, "
            f"min {min(scores):.2f}, median {statistics.median(scores):.2f}, max {max(scores):.2f}"
        )
        ranking.append((len(scores), statistics.median(scores), prompt))
    detected = [row for row in ranking if row[0] > 0]
    if not detected:
        print("best prompt: none of the prompts fired")
        return
    most_boxes, most_median, most_prompt = max(detected, key=lambda row: (row[0], row[1]))
    _, best_median, best_prompt = max(detected, key=lambda row: (row[1], row[0]))
    print(f"most boxes: {most_prompt} ({most_boxes} detections, median score {most_median:.2f})")
    print(f"highest median score: {best_prompt} ({best_median:.2f})")


def main() -> None:
    args = parse_args()
    config = load_config(args.config)
    apply_overrides(config, args)
    prompts = [str(prompt).lower() for prompt in config["prompts"]]
    for prompt in config["animal_prompts"]:
        COLORS.setdefault(str(prompt).lower(), COLORS["tortoise"])
    model_size = config["model_size"]
    try:
        model_id = config["models"][model_size]
    except KeyError as exc:
        raise SystemExit(f"Unknown model_size {model_size!r}. Use one of {list(config['models'])}.") from exc

    frames = list_frames(config["frames_dir"])
    selected = select_frames(frames, int(config["every_n_frames"]), args.frames)
    device = pick_device()
    print(f"device: {device}")
    print(f"model: {model_id}")
    print(f"species: {config.get('species')}  fps: {config['fps']}")
    print(f"prompts: {prompts}")
    print(f"frames: {[frame_number(path) for path in selected]}")

    processor = AutoProcessor.from_pretrained(model_id)
    model = AutoModelForZeroShotObjectDetection.from_pretrained(model_id).to(device)
    model.eval()

    payload_frames = []
    overlays_dir = config["overlays_dir"]
    overlays_dir.mkdir(parents=True, exist_ok=True)
    active_device = device
    for index, path in enumerate(selected):
        image = Image.open(path).convert("RGB")
        try:
            detections = detect_frame(
                image,
                prompts,
                processor,
                model,
                active_device,
                float(config["box_threshold"]),
                float(config["text_threshold"]),
            )
        except RuntimeError as exc:
            if active_device.type == "cpu":
                raise
            print(f"{active_device.type} failed ({exc}). Falling back to CPU.")
            active_device = torch.device("cpu")
            model = model.to(active_device)
            detections = detect_frame(
                image,
                prompts,
                processor,
                model,
                active_device,
                float(config["box_threshold"]),
                float(config["text_threshold"]),
            )
        number = frame_number(path)
        payload_frames.append(
            {"frame": number, "file": path.name, "detections": detections}
        )
        overlay = draw_overlay(image, detections, number)
        overlay_path = overlays_dir / path.name
        overlay.save(overlay_path, quality=90)
        labels = ", ".join(f"{item['label']} {item['score']:.2f}" for item in detections) or "none"
        print(f"[{index + 1}/{len(selected)}] frame {number}: {labels}")
        print(f"  overlay: {overlay_path}")

    payload = {
        "species": config.get("species"),
        "fps": config["fps"],
        "source_video": config.get("source_video"),
        "model_id": model_id,
        "device": str(active_device),
        "prompts": prompts,
        "animal_prompts": config["animal_prompts"],
        "lamp_prompts": config.get("lamp_prompts", []),
        "box_threshold": config["box_threshold"],
        "text_threshold": config["text_threshold"],
        "frames": payload_frames,
    }
    detections_path = config["detections_path"]
    detections_path.parent.mkdir(parents=True, exist_ok=True)
    detections_path.write_text(json.dumps(payload, indent=2) + "\n")
    print(f"wrote {detections_path}")
    summarize(payload_frames, config["animal_prompts"], prompts)


if __name__ == "__main__":
    main()
