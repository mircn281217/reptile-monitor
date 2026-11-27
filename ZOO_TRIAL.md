# Trying Reptile Monitor at your zoo

A short guide for keepers and researchers. This is a student research prototype, not a finished product.

## What it does

You give it video from a fixed camera over an enclosure. It tells you, for each animal and each second:

- where it was (which zone you drew, for example under the left lamp, under the right lamp, or elsewhere),
- whether it was walking or still,
- a heat map of where it spent time.

It also says how much of that was **seen** and how much was **inferred** (the animal was hidden, so the position is a guess). The two are always shown separately, and a person confirms each animal, so nothing is silently wrong.

## What it does not do

- It does not decide welfare or health. It measures movement and position.
- It cannot see behaviors like eating, basking or digging yet.
- Distances are in pixels, not centimetres, until a scale is set.
- It was tested on one 2-minute clip of three tortoises. Treat every number as preliminary until it has been checked against your own observers.

## Privacy

Video and frames stay on the computer that runs the tool. Nothing is uploaded. The code and the pretrained models are downloaded once; your footage is never sent anywhere. Keep footage out of any shared copy of the code.

## What you need

- A Mac or Linux computer. About 1 second of processing per frame per animal on a recent Mac (a 2-minute clip at 1 frame per second takes a few minutes).
- Python 3.11 and a few GB of free disk for the code and pretrained models.
- A fixed camera that does not move during the clip. The tool warns if it does.
- Someone who can click on each animal in the first frame, and on an animal again if the tool loses it.

## How a trial works

1. Pick a 2 to 10 minute clip. Cut it into frames: `scripts/extract_frames.sh clip.mov 1 data/frames_clip 120`.
2. Find the animals: `python src/detect.py`, then confirm them with `python src/review.py first-frame`.
3. Draw your zones once: `python src/draw_zones.py --image data/frames_clip/00001.jpg --out data/zones.json zone_a zone_b`.
4. Track: `python src/track.py`. If it loses an animal you can see, re-click it with `--reprompt` (see README).
5. Measure: `python src/metrics.py --tracks out/tracks.csv --zones data/zones.json --out-dir out/metrics/run1 --frames data/frames_clip`.
6. **Check it.** Code the same clip by hand, one label per second, and compare. `cvlib/score.py` gives percent agreement and Cohen's kappa. This step matters more than any number the tool gives you.

## What we would like back

- Whether the zones and movement numbers match what your keepers see.
- Which behaviors matter most to you next.
- Any place the tool got it wrong. Those are the most useful.

## Contact

Zoë Yu, University of Michigan (biology and CS), V1 Michigan project studio. Add your preferred contact before sharing.
