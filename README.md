# Reptile Monitor

**Measure how reptiles use their space from a fixed camera, using pretrained AI and a human check. No model training and no labeled data needed.**

Reptile Monitor finds and follows each animal in enclosure video, then works out when it is walking or still, which areas it uses, how far it moves and where it spends time. A person confirms which animal is which, my own plain-Python code does every number, and every result is checked against hand-coded observations. Measured time, guessed time and human-confirmed time are always kept apart.

Built by [Zoë Yu](https://github.com/mircn281217), University of Michigan (Biology major, CS minor), for the V1 Michigan project studio.

![Live tracker: three tortoises, with the numbers filling in as the video plays](docs/assets/tracker_demo.gif)

*A 10x time-lapse of a real 49-minute run (3 tortoises, one fixed camera). Solid boxes are measured. Dashed boxes are guesses or human-confirmed and are never counted as measured time. Footage is shown with the zoo's permission; the full footage is not in this repo.*

## What it measures

| Output | Status |
|---|---|
| Walking vs still, per animal, per second | Measured |
| Time in each zone, number of visits | Measured |
| Distance and speed | Measured, in pixels (no cm calibration yet) |
| Heat maps of space use | Measured |
| Snakes: body-occupancy map and height use | Early test, not validated |
| Alerts: long rest, out of view, close contact | Simple rules on the measurements (demo) |
| Mating, biting, fighting | **Not detected** |

![Rule-based alerts on real tracks](docs/assets/alert_demo.gif)

*Alerts are plain rules: an animal still for 60 s, not seen for 60 s, or two measured animals within 200 px. "Close contact" only means near each other. It is not a behavior call.*

## How it works

```
fixed-camera video (1 frame per second)
  -> Grounding DINO finds animals from the word "tortoise"   (pretrained)
  -> a person confirms which animal is which, once            (human)
  -> SAM 2 follows each animal and outlines it                (pretrained)
  -> tracks.csv: one position per animal per second + a status flag
  -> measurement code (plain Python): walking/still, zones, distance, drift check
  -> figures, heat maps, alerts, and a check against a hand-coded key
```

Every number comes from `tracks.csv`, so a rule change (for example the walking threshold) is re-run and every graph updates. The AI only finds and follows. It never makes a measurement.

## Results (preliminary, one person scoring, one camera)

**Long run: 49 minutes, 3 tortoises, 25 two-minute segments, no training.**

- Sitting tortoise (animal 1): followed for the whole run, always in the same spot.
- Walking tortoise (animal 3): walking 1,579 s and still 202 s (both measured). Another 508 s the box is on the animal but no zone or speed is counted ("matched far"), and 659 s it is not visible.
- At least 48,416 px travelled, median speed 27 px/s, 31 walking bouts and 21 still bouts.
- Zone visits: lamp_left 36, lamp_right 22, outside 61.
- Palm-side tortoise (animal 2): measured for only 454 s because it sits behind leaves. I checked a crop of its spot once a minute for the whole run. From about 07:00 on it is still, which I record as 2,100 s **human-confirmed, not measured**.

![Activity strip over 49 minutes](docs/assets/activity_strip.png)
![Distance and speed](docs/assets/distance_speed.png)
![Zone visits](docs/assets/zone_visits.png)
![Heat map of the walking tortoise](docs/assets/walker_heatmap.jpg)

**Checked against a person.** I judged 40 frames by eye without seeing the tool's answers, then scored them. Percent agreement with the 95% range:

| Question | Agreement | 95% range |
|---|---|---|
| Box is on the walker (random frames) | 21/23 = 91% | 73-98% |
| Box is on the walker (matched-far frames) | 10/10 = 100% | 72-100% |
| Zone, on frames the tool measured | 12/14 = 86% (kappa 0.78) | 60-96% |
| Walking vs still, on frames the tool measured | 14/14 = 100% | 78-100% |

The tool had no position on about half of the random frames, so it undercounts walking. The samples are small (14 measured frames), so read this as "looks right", not "proven".

**Two earlier 2-minute clips, scored against a hand-coded key:**

| | Zone | Walking vs still |
|---|---|---|
| Clip 1 (tuned run) | 93% (kappa 0.87) | 73% (kappa 0.50) |
| Clip 2 (untouched baseline) | 70% (kappa 0.53) | 59% (kappa 0.30) |

Clip 2 is the honest number: nothing was tuned on it. It also exposed a bug where overlapping animals merge IDs. The fix, a held "inferred" box that is never counted as measured, is what the long run uses. Full tables and per-animal results are in [`docs/TECHNICAL_NOTES.md`](docs/TECHNICAL_NOTES.md).

## Snakes (early test)

I ran three handheld 30-second snake clips through the same pipeline (find, follow, measure, plot) with no training. Snakes are long, so the center of the mask is misleading. For snakes the tool draws a **body-occupancy map** (how much of the time each pixel was covered by the body) and a **height plot** (how high the body sits above the floor line, in pixels).

![SAM 2 outlining and following a snake](docs/assets/snake_demo.gif)

![Snake 1: body occupancy, height use and height over time](docs/assets/snake_1_space_use.jpg)
![Snake 3: mostly hidden behind a log and leaves](docs/assets/snake_3_space_use.jpg)

What I learned:
- **Camera shake looks like walking.** Without correction, the tool called snake 1 "walking" for 21 of 29 s, but the camera was handheld. After correcting for the measured picture shift, the snake is still. This is why the tool has a camera-drift check.
- **Hidden animals are a problem.** In snake 3, most of the body is behind a log and leaves, so the mask follows only the visible patch. The tool measures that part, not the whole animal.
- **Not validated.** There is no hand-coded key for the snakes, no climbing state, and heights are in pixels, not centimeters. These clips show the idea works on a second kind of animal, not that the numbers are right. The first real snake test needs a fixed camera.

## Limits

- Pixels, not centimeters. Distances are lower bounds at 1 frame per second.
- One camera and one enclosure type, scored by one person. A fresh third clip is the next real test.
- Look-alike animals can swap IDs. One swap was found and fixed; one 2-minute segment (about 2,521-2,640 s) is still uncertain.
- Animals behind leaves are hard: the tool loses them, so their time is reported as not seen or human-confirmed, never as measured.
- Snake clips (handheld) were an early test. They are not validated and have no hand-coded key.
- Mating, biting and fighting are not detected. Detecting them would need a model that learns from motion over time plus a person confirming each case.
- An optional video-AI layer can suggest events, but its output is never used in measured numbers, and in my tests it found 2 of 3 tortoises.

## Privacy

Footage, frames, answer keys and model outputs stay on the local machine and are not in this repo (see `.gitignore`). The short clips shown above are used with the zoo's permission.

## Run it

```bash
python3.11 -m venv .venv
source .venv/bin/activate
pip install -r requirements.txt
pytest
```

You need your own fixed-camera frames at 1 frame per second. Settings are in `config.yaml`, and the commands for each step (detect, track, measure, the long-run pipeline, the report and the alerts) are in [`docs/TECHNICAL_NOTES.md`](docs/TECHNICAL_NOTES.md) and `ZOO_TRIAL.md`. `scripts/find_alerts.py` makes the alerts, `scripts/long_report.py` makes the graphs, and `scripts/make_live_video.py` makes the live-tracker video.

## Credits

[Grounding DINO](https://github.com/IDEA-Research/GroundingDINO) (IDEA Research) and [SAM 2](https://github.com/facebookresearch/sam2) (Meta) are used as released, with no changes. ZooMonitor and the ROAM toolkit (Chen et al.) are related work on the behavior-scoring side.
