#!/usr/bin/env bash
set -euo pipefail
cd "$(dirname "$0")/../.."
build=.dusk/aerial
output=${OUTPUT:-examples/56-dusk-magpies-clouds.mp4}
landscapes=examples/29-dusk-gpu-camera.mp4
mkdir -p "$build" examples
if [[ ! -s "$build/near" || scripts/aerial/depth.py -nt "$build/near" ]]; then
    uv run scripts/aerial/depth.py
fi
binary=$build/aerial
for input in scripts/aerial/*.{cu,cuh,hpp} scripts/magpies/{device.cuh,plumage.cuh,feathers.hpp,flight.hpp}; do
    if [[ "$input" -nt "$binary" ]]; then
        nvcc -std=c++17 -arch=native -O3 scripts/aerial/main.cu -o "$binary"
        break
    fi
done

encoder=${FFMPEG:-ffmpeg}
if [[ -z ${FFMPEG:-} ]] && ! command -v ffmpeg >/dev/null; then
    encoder=$(uv run --no-project --with imageio-ffmpeg python -c 'import imageio_ffmpeg as f; print(f.get_ffmpeg_exe())')
fi
temp=$(mktemp --suffix=.mp4 "$build/film-XXXXXX")
trap 'rm -f "$temp"' EXIT
# Frame 698 meets the flock's downbeat at 153.125 s of the recording.
time "$binary" <("$encoder" -loglevel error -i "$landscapes" -an -f rawvideo -pix_fmt bgr24 -) |
    "$encoder" -loglevel error -y -f rawvideo -pix_fmt bgr24 -s 1024x640 -r 24 -i - \
        -ss 124.041667 -i src/assets/ambient.mp3 -t 40.708333 -c:v libx264 -preset fast -crf 16 \
        -pix_fmt yuv420p -c:a aac -b:a 192k -af afade=t=in:d=0.12,afade=t=out:st=39.5:d=1.2 \
        -movflags +faststart "$temp"
chmod 644 "$temp"
mv "$temp" "$output"
echo "$output"
