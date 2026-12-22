# Reptile monitor

Turns fixed-camera enclosure video into checkable behavior and space-use numbers. Step 1 finds each animal and the heat lamps with a pretrained Grounding DINO model, step 2 tracks them with SAM 2, step 3 measures states, zones and heat maps with plain Python. A person confirms every animal. Nothing is trained, and video and frames stay on this machine. **Research prototype: checked on two short clips (the second one found a tracking bug). See "Results so far" and `ZOO_TRIAL.md`.**

In the author's test setup (footage is not in this repo), frames are `data/frames_8854/00001.jpg` through `00120.jpg`, 1920×1080, one frame per second (1 fps), covering the first 2 minutes of `~/Downloads/IMG_8854.MOV`. There is no `00000.jpg`. Earlier results are kept in `out/runs/old_frames/` (2 fps frames in `data/frames`) and `out/runs/fps0.5/` (the 0.5 fps cut this replaced).

## Setup

```bash
python3.11 -m venv .venv
source .venv/bin/activate
pip install -r requirements.txt
```

This Mac did not have Python 3.11, so the environment was created with Homebrew `python@3.11` (3.11.18).

## Frame rate

`fps` is set per species in `config.yaml` (`species`, `species_fps`). Tortoises are set to 1 fps to match `data/frames_8854`; fast lizards should use 10 to 15. The value must match how `data/frames` was extracted. Changing it does not re-extract frames:

```bash
ffmpeg -i INPUT.MOV -vf fps=2 -q:v 2 data/frames/%05d.jpg
```

Set `source_video` in `config.yaml` to the original clip and keep that file. Full-rate activity measures will read it later. The phone clips in Downloads are HDR (HLG HEVC), so convert to SDR before re-extracting if colours look washed out.

## Step 1 — detect

```bash
python src/detect.py
```

Uses `config.yaml`. By default it scores the first frame plus every 20th frame (`1, 20, 40, …, 120`) with `IDEA-Research/grounding-dino-base`.

Writes:

- `out/detections.json` — per frame, `{label, score, box_xyxy}`
- `out/overlays/` — the same frame with boxes and scores drawn on it

Options, for comparisons that should not overwrite the main output:

```bash
python src/detect.py --frames 1 30                      # chosen frames only
python src/detect.py --model-size tiny --out-dir out/runs/tiny
python src/detect.py --animal-prompts turtle --out-dir out/runs/base_turtle
```

`box_threshold` stays at 0.25. False boxes are removed in a review step, not by raising the threshold. Heat-lamp boxes are zone suggestions only; zones are confirmed or redrawn by hand.

Device order is CUDA, then MPS, then CPU. If MPS rejects an op, the script continues on CPU.

The current transformers docs (5.22) pass labels as a list (`[["tortoise", "heat lamp", "water dish"]]`) and call the score cutoff `threshold`. The checkpoint card still shows the older `"tortoise. heat lamp."` string and `box_threshold`. This script follows the docs. `box_threshold` in `config.yaml` is that `threshold` argument.

## Step 2 — track

SAM 2.1 video predictor, official repo, pretrained tiny checkpoint. Install (already done in `.venv`):

```bash
SAM2_BUILD_CUDA=0 pip install -r requirements.txt   # SAM-2 is pinned to a commit
mkdir -p checkpoints
curl -L -o checkpoints/sam2.1_hiera_tiny.pt \
  https://dl.fbaipublicfiles.com/segment_anything_2/092824/sam2.1_hiera_tiny.pt
```

The warning `cannot import name '_C'` is expected without the CUDA extension. It only skips small hole-filling in masks.

On this Mac (MPS) tracking takes about 1 s per frame for three animals, so 120 frames take about 2–3 minutes.

1. Confirm animals on frame 1. Detector boxes are numbered. In the window, click a box to delete it, click an animal to add it (right-click undoes the last click), and close the window to save. The tortoise in the plants is at about (1600, 455).

   ```bash
   python src/review.py first-frame
   python src/review.py first-frame --no-gui --delete 2 --add 1600 455   # same, without a window
   ```

   Kept boxes get IDs 1, 2, … then clicked animals. Saved to `out/review/animals.json`.

2. Track:

   ```bash
   python src/track.py
   ```

   Chunks of `chunk_size` frames. The last masks of a chunk seed the next one, so IDs carry over. Every `redetect_every` frames the detector runs again. A tortoise box that is not on a tracked animal is a candidate: in a terminal you're asked `accept / reject / existing id`, otherwise it is saved as pending (`--no-prompt` forces that).

3. Pending candidates:

   ```bash
   python src/review.py candidates --list
   python src/review.py candidates --accept f00010_1           # new animal
   python src/review.py candidates --accept f00090_1 --as 2    # animal 2 came back
   python src/review.py candidates --reject f00020_1
   python src/track.py --start 10                              # re-track from the earliest accepted frame
   ```

4. Fix drift with one click, then continue from that frame (earlier frames are kept):

   ```bash
   python src/track.py --reprompt 61 2 1450 400    # frame, animal_id, x, y
   ```

If two IDs end up on one animal (mask overlap above `duplicate_max_overlap`), `overlap_mode` in `config.yaml` decides what happens. In both modes the script prints the `--reprompt` command that swaps the IDs back.

- `drop` (the default) marks the weaker ID `lost` until it is prompted again.
- `reid` (`src/reid.py`) keeps the weaker ID and writes its last measured box with `position_status = inferred_overlap` and `visible = 0`. At each chunk start, the detector boxes are matched to IDs that are held or lost, and a matched ID is tracked again from its box. Every ID takes part in the matching, so a box on an animal that is already tracked can't be given to a hidden one. Each box gets at most one ID, and each ID at most one box.
  - `reid_min_iou: 0.1`: a box can match an ID if its IoU with the ID's last known box is at least this,
  - `reid_max_dist_px: 150`: or if the two box centres are at most this many pixels apart.

  Both thresholds are untuned starting guesses, not measured values.

Tests for `reid.py`: `python -m pytest tests`.

Writes:

- `out/tracks.csv`: one row per frame per animal, with columns `frame, t_seconds, animal_id, cx, cy, area, x0, y0, x1, y1, visible, position_status`. `t_seconds = (frame - 1) / fps`. Centroid, area (pixels) and inclusive box come from the mask. When `visible` is 0, `area` is 0 and the coordinates are empty, except in `inferred_overlap` rows. `position_status` is `measured` (the mask saw the animal), `lost` (no position), or `inferred_overlap` (reid mode only: hidden by another animal's mask, with the coordinates copied from the last `measured` row and `visible` still 0). `metrics.py` counts only `measured` rows as positions.
- `out/masks/00001.png …`: 8-bit, pixel value = `animal_id`, 0 = background.
- `out/track_overlays/` and `out/track_strip.jpg`: masks with ID labels.

`--work-dir DIR` puts all of the above under `DIR` for test runs. The test run in `out/runs/track_test/` used my clicks, not yours.

Colab is not needed at this speed. For a long clip on Colab GPU: upload the project folder to your own Drive, then `!pip install -r requirements.txt`, the `curl` line above, and `!python src/track.py --no-prompt`. Review candidates afterwards with `review.py candidates`.

## Step 3: measure (states, zones, heat maps)

```bash
python src/metrics.py --tracks out/tracks.csv --zones data/zones.json \
    --out-dir out/metrics/run1 --frames data/frames_8854 --fps 1
```

`--my-cv-dir` defaults to `cvlib/`, which holds the measurement code (see `cvlib/README.md`).
Zones are polygons in pixels. Draw them once per camera view:

```bash
python src/draw_zones.py --image data/frames_8854/00001.jpg --out data/zones.json lamp_left lamp_right
```

(`examples/zones.example.json` shows the format.) Writes, into `--out-dir`:

- `states.csv`: per frame and animal, `state` (walking / stationary / not_visible), `zone`, and `measured` (true only when the animal was seen)
- `summary.json`: seconds by state, seconds by zone (**seen** and **inferred** kept separate, never added), a lower-bound path length, camera drift check, every setting used, a fingerprint of the input files and package versions
- `heatmaps/animal_N.png` and `debug_tracks.jpg`

Defaults: walking at or above 10 px/s, stationary below 4 px/s, runs shorter than 3 samples cleaned up, steps under 3 px ignored as jitter, hidden time inferred for at most 60 s. These thresholds are guesses for a slow tortoise at 1 fps. Re-check them for your animal and camera.

`python src/heat_pretty.py --tracks ... --frame ... --out ...` draws a smooth heat map of seen positions for slides.

Measured and inferred time are separate lines and are never added together:

- `lamp_right`, seen: frames with `visible = 1` and the centre of the mask in the zone.
- `lamp_right (inferred)`: frames after the animal was last seen there and then hidden, up to the cap. This is an inference from the zone rule, not a measurement.

Frames from a video: `scripts/extract_frames.sh INPUT.MOV 1 data/frames_clip 120` (1 fps, first 120 s).

## Results so far (preliminary)

One 2-minute clip, 3 tortoises, 1 fps, fixed camera. Human re-clicks on one animal at frames 61, 90 and 115 (`--reprompt`). Compared second by second with a hand-coded key made by the author.

- Zone (which lamp zone): **93% agreement, kappa 0.87**.
- Movement (walking vs still): **73% agreement, kappa 0.50**. For the one partly hidden animal: 42%.
- The tracker lost an animal for 50 of 360 animal-seconds, mostly behind plant leaves.

Read these with care:

- Most movement labels for two of the three animals in the key were filled with a default after the author checked them, so 73% is generous.
- When leaves cover or uncover part of a shell, the mask centre jumps and the tool can call that walking.
- When two tortoises overlap, the tracker can merge them. A human re-click fixes it. A test at 2 fps made tracking worse, not better.
- Distances are pixels, not centimetres. Nothing here has been validated on other animals, enclosures or cameras.

## Second clip (untouched baseline, then a bug found)

A second 2-minute clip was cut from a random start (847 s) of the same long video, with the same camera and the same settings. Tracking was run once with no human re-clicks. Three candidate detections were left pending (one far-left tortoise at frames 110 and 120, one at frame 70). The key was made by the author after the run, and the author did not look at the tool's output while coding it.

| | Zone | State |
|---|---|---|
| All animals | 70% (kappa 0.53) | 59% (kappa 0.30) |
| Animal 1, centre, easy | 100% | 100% |
| Animal 2, bottom left | 21% | 25% |
| Animal 3, behind a leaf | 88% | 52% |

What this shows:

- This is worse than clip 1 (93% zone, 73% movement). Clip 1 had human re-clicks and clip 2 did not, so the two are not a fair match, but the gap is large.
- Animal 2 was lost at about frame 31, when its mask overlapped animal 3's and the tracker marked it not visible. It was tracked in only 30 of 120 frames. Scoring counts a not-visible frame as a miss.
- Animal 3 sits behind a leaf. Its mask centre jumps as the leaf covers and uncovers it, so the tool called it walking for 55 frames when the key says stationary.
- **The key is mostly defaults.** Animals 1 and 2 are all one label, and most of animal 3's labels were defaulted, so these numbers are rough.
- Because the ID merge was found on this clip, clip 2 is now a bug-finding clip. It is not a clean held-out test any more. A third clip is needed for that.

## Snake clips (three 30-second trials)

Three short snake clips were run through the same steps (detect, track, measure, plot) as the tortoises: one animal each, 2 fps, no training. They are a first look, not results. The snake was boxed and followed in every clip, and what happened next depended on the camera and on what hid the animal.

| Clip | Camera | What the tool did | What it means |
|---|---|---|---|
| IMG_8886 (29 s) | handheld, 82 px worst shift | Boxed at score 0.88, masked in 58 of 58 frames | Without correction the tool said "walking" for 21 of 29 s. That was camera shake. |
| IMG_8888 (29 s) | handheld, 29 px worst shift | Boxed at 0.47 and masked in 58 of 58 frames | Mean body height rose from about 135 to about 210 px, a small climb or change of position. |
| IMG_8855, 30 to 60 s | steadiest of the long clips, 15 px | Masked in 60 of 60 frames, area 16,000 to 20,000 px | Most of the snake is behind a log and leaves. The mask follows one visible patch, which stays still, and misses a head that lifts at the end. |

What was added for snakes:

- `src/snake_plots.py` draws a body-occupancy map (share of time each pixel is covered by the body, not the centre point, which is misleading for a long animal), an optional head trace, and a height histogram with height over time. `--stabilize` removes camera shake by moving each mask back by the measured picture shift. It does not fix a camera that pans or zooms.
- The head trace needs the head position on frame 1 (`--head X Y`) and follows the body end nearest the last head, so it can flip if the snake coils. Check it by eye.
- Heights are pixels above the lowest mask point seen (or `--floor-y`), not centimetres.

Limits:

- **Handheld footage does not meet the fixed-camera requirement.** The measure step prints a drift warning. Do not trust walking, distance or zone numbers when it appears. IMG_8861 (6 min) shifted at least 62 px in every 30-second window and was not run.
- **Hidden animals:** when plants or logs cover most of the snake, the mask follows only the visible part. The tool then measures that part, not the animal.
- **No climbing state yet.** Climbing is not measured as a state. The height plot is the nearest thing, and none of these three clips shows a clear climb. A clip filmed from a fixed spot where the snake climbs is the first real test.
- **No hand-coded key** was made for any snake clip, so there is no accuracy number.
- The papers read for snake behavior (hognose snakes in two habitats, an emerald tree boa, bearded dragons) use hand coding and time budgets with hiding versus exposed and activity categories. This tool's seen versus hidden time lines up with that idea. It has not been checked against them.

## Long video (49 minutes, three tortoises, one fixed camera)

`scripts/run_long.py` cuts one long video into 2-minute segments (1 frame per second) and tracks them in order. The first segment asks you to confirm the animals. Later segments start from the last masks of the one before. `scripts/long_report.py` makes activity, walk/rest bouts, distance, zone visits and path figures. `scripts/make_live_video.py` makes a time-lapse video with the numbers filling in. Footage and results stay on the local computer.

`scripts/make_recruiting_video.py` builds an 80-second recruiting video (1920×1080, no voice-over). `--mode public` uses drawn graphics only: dots, trails, zone polygons and colour grids, with no zoo footage. `--mode private` reuses `make_live_video.py` for the tortoise scene and stamps "PRIVATE - do not share" on every frame. On-screen numbers are read from `out/long`, `out/spotcheck2` and `out/progress`. The videos are written under `out/recruiting/` and are not committed.

Run on the full 2,948 s video, no training:

| Animal | What the tool measured |
|---|---|
| 1 (sitting tortoise) | measured for all 2,948 s, always at the same spot |
| 3 (the walker) | walking 1,579 s and still 202 s (measured); 508 s matched far (box on the walker, no zone or speed counted); 659 s not visible. Distance at least 48,416 px, median speed 27 px/s |
| 2 (tortoise behind palm leaves) | measured for only 454 s (segment 1 and segments 22-25) |

Blind spot-check (40 frames judged by eye without seeing the tool's answers): the box was on the walker in 21 of 23 random frames and 10 of 10 matched-far frames. When the tool measured, zone agreed in 12 of 14 frames and movement in 14 of 14. Samples are small, so this says "looks right", not a tight number. Matched-far rows are never given a zone or a state, so strict scoring marks them as disagreeing. That is by design.

Limits found on this video:

- **ID 2 is not tracked.** A tortoise sits behind palm leaves for most of the video. SAM 2 lost it in segment 1 and the detector sees it in only a few frames. A person looked at its spot once a minute for all 49 minutes and confirmed the same tortoise stays there from about 07:00 to the end. That time is reported as "human-confirmed still", never as measured (`out/id2_check/human_confirmed.json`, local only).
- **Manual seed does not fix it.** An optional human click for one missing animal exists (`--manual-seed`, off by default). On segment 3 the mask started on the palm tortoise, then drifted onto the leaves and then onto the walker, so it was not used. A wrong measured position is worse than a lost one.
- **ID swaps are possible between look-alike tortoises.** One real swap (817 s) was fixed with a drop rule (a measured jump over 400 px that lands on another animal's last box is dropped). Segment 22 (about 2,521-2,640 s) is still uncertain: ID 3 can sit on the wrong tortoise for a few seconds, marked inferred and not counted.
- **Walking time is slightly undercounted.** The tool had no position on some frames where the walker was visible.
- Distances are pixels, not cm, and a lower bound at 1 frame per second. One video and one person scored it.

## Not done yet

Fixing the ID merge: `overlap_mode: reid` keeps a hidden animal's ID and labels its frames `inferred_overlap`, and it has now run on the 49-minute video (see above). The ID merge on clip 2 has not been re-run with it. A held animal stays held until it is measured again, so it would also hold an animal that really walked away (labelled as a guess). Third clip for a clean held-out test. Pixel-to-centimetre calibration, a second human coder, more clips, an automatic check for the mask-jump problem, and the optional video-AI search layer (never to touch the measurements).
