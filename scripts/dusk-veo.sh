#!/usr/bin/env bash
# Keep partner nodes separate from the offline Wan server and its queue.
set -euo pipefail
cd "$(dirname "$0")/.."
root="$PWD/.dusk"
user="$root/veo-user"
input="$root/veo-input"
mkdir -p "$user/default/workflows/veo" "$input" "$root/veo-output"
cp --update=none scripts/dusk-veo.json "$user/default/workflows/veo/"
cp "$root/ComfyUI/input/dusk-grass.png" "$input/"
cd "$root/ComfyUI"
exec uv run --no-project --python .venv/bin/python python main.py \
  --cpu --listen 127.0.0.1 --port 8189 --disable-auto-launch --disable-all-custom-nodes \
  --user-directory "$user" --output-directory "$root/veo-output" \
  --input-directory "$input" --temp-directory "$root/veo-temp"
