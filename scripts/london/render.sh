#!/usr/bin/env bash
set -euo pipefail
cd "$(dirname "$0")/../.."
build=.dusk/london
mkdir -p "$build" examples
case "$*" in
    "") output=${OUTPUT:-examples/52-dusk-london.mp4} ;;
    --height) output=${OUTPUT:-examples/53-dusk-thames.mp4} ;;
    --river) output=${OUTPUT:-examples/54-dusk-river.mp4} ;;
    *) echo "Usage: $0 [--height | --river]" >&2; exit 2 ;;
esac
if [[ ! -s "$build/reference.mp4" ]]; then
    uv run --no-project python scripts/london/reference.py
fi
for input in "$build/reference.mp4" originals/dusk-london.png examples/24-dusk-veo-rainbow-mist.mp4 \
             scripts/london/fields.py scripts/dusk_brush.py scripts/gpu/dusk.py; do
    if [[ "$input" -nt "$build/weather" || ! -s "$build/fields" || ! -s "$build/surface" || ! -s "$build/plate" ]]; then
        time uv run scripts/london/fields.py
        break
    fi
done
binary=$build/london
for input in scripts/london/*.{cu,cuh} scripts/journey/water.cuh scripts/magpies/device.cuh; do
    if [[ "$input" -nt "$binary" ]]; then
        nvcc -std=c++17 -arch=native -O3 scripts/london/main.cu -o "$binary"
        break
    fi
done

encoder=${FFMPEG:-ffmpeg}
if [[ -z ${FFMPEG:-} ]] && ! command -v ffmpeg >/dev/null; then
    encoder=$(uv run --no-project --with imageio-ffmpeg python -c 'import imageio_ffmpeg as f; print(f.get_ffmpeg_exe())')
fi
temp=$(mktemp --suffix=.mp4 "$build/shot-XXXXXX")
trap 'rm -f "$temp"' EXIT
time "$binary" "${CAMERA:-0}" "${MOTION:-1}" "${LIGHT:-1}" "$@" | "$encoder" -loglevel error -y \
    -f rawvideo -pix_fmt bgr24 -s 1024x640 -r 24 -i - -ss 124.083333 -i src/assets/ambient.mp3 \
    -t 7 -c:v libx264 -preset fast -crf 16 -pix_fmt yuv420p -c:a aac -b:a 192k \
    -af afade=t=in:d=0.1,afade=t=out:st=6.4:d=0.6 -movflags +faststart "$temp"
chmod 644 "$temp"
mv "$temp" "$output"
echo "$output"
