#!/usr/bin/env bash
set -euo pipefail
cd "$(dirname "$0")/../.."
case "$*" in
    "") output=examples/48-dusk-magpies-five-and-five.mp4 ;;
    --half-rate) output=examples/49-dusk-magpies-half-rate.mp4 ;;
    --locked) output=examples/50-dusk-magpies-locked.mp4 ;;
    *) echo "Usage: $0 [--half-rate | --locked]" >&2; exit 2 ;;
esac
build=.dusk/native
mkdir -p "$build" examples
binary=$build/magpies
for input in scripts/magpies/* scripts/gpu/{flow,lens,platform}.cu; do
    if [[ "$input" -nt "$binary" ]]; then
        nvcc -std=c++17 -arch=native -O3 scripts/magpies/main.cu -lcufft -lpng -o "$binary"
        break
    fi
done

# On the GB10 the earlier studies installed a standalone FFmpeg via imageio.
encoder=${FFMPEG:-ffmpeg}
if [[ -z ${FFMPEG:-} ]] && ! command -v ffmpeg >/dev/null; then
    encoder=$(uv run --no-project --with imageio-ffmpeg python -c 'import imageio_ffmpeg as f; print(f.get_ffmpeg_exe())')
fi
temp=$(mktemp --suffix=.mp4 "$build/flight-XXXXXX")
trap 'rm -f "$temp"' EXIT
time "$binary" "$@" | "$encoder" -loglevel error -y -f rawvideo -pix_fmt bgr24 -s 1024x640 -r 24 -i - \
    -ss 153.125 -i src/assets/ambient.mp3 -t 11.64 -c:v libx264 -preset fast -crf 16 \
    -pix_fmt yuv420p -c:a aac -b:a 192k -af afade=t=in:d=0.1,afade=t=out:st=11:d=0.6 \
    -movflags +faststart "$temp"
chmod 644 "$temp"
mv "$temp" "$output"
echo "$output"
