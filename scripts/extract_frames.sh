#!/usr/bin/env bash
# Cut a video into numbered frames at a fixed rate. Frames never leave this machine.
# usage: scripts/extract_frames.sh INPUT_VIDEO FPS OUTPUT_DIR [SECONDS]
set -euo pipefail
in="$1"; fps="$2"; out="$3"; secs="${4:-}"
mkdir -p "$out"
if [ -n "$secs" ]; then
  ffmpeg -i "$in" -t "$secs" -vf "fps=$fps" -q:v 2 "$out/%05d.jpg"
else
  ffmpeg -i "$in" -vf "fps=$fps" -q:v 2 "$out/%05d.jpg"
fi
echo "wrote $(ls "$out" | wc -l) frames to $out at $fps fps"
