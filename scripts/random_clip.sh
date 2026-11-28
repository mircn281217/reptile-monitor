#!/usr/bin/env bash
# Pick a random 2-minute stretch of a long video (after the first 130 s, which the
# first test clip used) and cut it into 1 fps frames.
# usage: scripts/random_clip.sh INPUT_VIDEO OUTPUT_DIR
set -euo pipefail
in="$1"; out="$2"
dur=$(ffprobe -v error -show_entries format=duration -of csv=p=0 "$in")
start=$(python3 -c "import random,sys; d=float('$dur'); print(int(random.uniform(130, d-125)))")
echo "video length ${dur}s, random start ${start}s"
"$(dirname "$0")/extract_frames.sh" "$in" 1 "$out" 120 "$start"
echo "$start" > "$out/START_SECONDS.txt"
