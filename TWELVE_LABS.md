# Twelve Labs layer (optional, suggestions only)

Twelve Labs (via its Jockey video agent) can read a clip and say what the animals seem to be doing. In this project it is a **second opinion**. It never writes into `tracks.csv`, `states.csv` or `summary.json`, and nothing it says counts as measured time. A person confirms anything before it is used.

## What it needs

- A Twelve Labs account and a knowledge store (a folder of videos on their servers).
- **Your video leaves this computer.** Upload only footage you are allowed to share. The 2-minute test clips were cut from the zoo video with ffmpeg and uploaded by hand. Keep the cut clips in `out/tl/` (ignored by Git).

```bash
mkdir -p out/tl
ffmpeg -ss 0 -t 120 -i INPUT.MOV -vf scale=1280:-2 -c:v libx264 -crf 23 -an out/tl/clip1.mp4
```

Upload the files inside the knowledge store's own page in Twelve Labs Playground (My Data > Knowledge Stores > your store > Upload), wait until they are "ready", then ask questions.

## What was tried (two 2-minute clips, 1 fps tool vs hand-coded key)

1. **Eating or drinking, interaction, mating:** nothing found in either clip, and its description says there is no contact and no food or water dish in view. That is probably right for these clips. They contain none of those behaviors, so this does **not** show whether it can find them.
2. **Walking / moving in place / stationary, counted per 10 seconds:** matched the key's walking count in 5 of 12 windows on clip 1 and 8 of 12 on clip 2. This tool's own tracking matched 8 of 12 on both.

| | Clip 1 | Clip 2 |
|---|---|---|
| This tool, walking count matches key | 8 / 12 | 8 / 12 |
| Twelve Labs, walking count matches key | 5 / 12 | 8 / 12 |

## Limits

- It never reported "moving in place" (0 in every window), so it cannot separate that state from still.
- It counted 2 tortoises where the key and the tracker have 3.
- It sometimes called a tortoise stationary during slow walking (clip 1, 30 to 70 s).
- The clip 2 key is mostly default labels (one walker in every window), so the clip 2 match is weak evidence.
- Counts are coarse (10-second windows) and it does not follow individual animals, so it cannot say which animal did what.
- Results can change between runs and are not a measurement.

## How to use it safely

- Label its output "AI-suggested". Keep it in its own file. Never add it to measured seconds.
- Use it to find moments worth a human look (for example "possible contact at 54 s"), then check the video yourself.
- Test it on a clip where the behavior really happens before trusting it for that behavior.
