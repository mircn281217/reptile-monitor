#!/usr/bin/env bash
# Cut a video into numbered frames at a fixed rate. Frames never leave this machine.
# usage: scripts/extract_frames.sh INPUT_VIDEO FPS OUTPUT_DIR [SECONDS] [START_SECONDS]
set -euo pipefail
in="$1"; fps="$2"; out="$3"; secs="${4:-}"; start="${5:-0}"
mkdir -p "$out"
args=(-ss "$start" -i "$in")
[ -n "$secs" ] && args+=(-t "$secs")
ffmpeg "${args[@]}" -vf "fps=$fps" -q:v 2 "$out/%05d.jpg"
echo "wrote $(ls "$out" | wc -l) frames to $out at $fps fps, starting at ${start}s"
