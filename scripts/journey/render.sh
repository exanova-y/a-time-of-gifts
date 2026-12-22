#!/usr/bin/env bash
set -euo pipefail
cd "$(dirname "$0")/../.."
build=.dusk/journey
mkdir -p "$build" examples
binary=$build/journey
for input in scripts/journey/* scripts/magpies/device.cuh; do
    if [[ "$input" -nt "$binary" ]]; then
        nvcc -std=c++17 -arch=native -O3 scripts/journey/main.cu -o "$binary"
        break
    fi
done

encoder=${FFMPEG:-ffmpeg}
if [[ -z ${FFMPEG:-} ]] && ! command -v ffmpeg >/dev/null; then
    encoder=$(uv run --no-project --with imageio-ffmpeg python -c 'import imageio_ffmpeg as f; print(f.get_ffmpeg_exe())')
fi
work=$(mktemp -d "$build/shots-XXXXXX")
trap 'rm -rf "$work"' EXIT
output=examples/51-dusk-a-time-of-gifts.mp4

decode() {
    local name=$1 input=$2
    shift 2
    "$encoder" -loglevel error -i "$input" "$@" -an -f rawvideo -pix_fmt bgr24 "$work/$name"
}

render() {
    for name in london quay; do
        decode "$name" "originals/dusk-$name.png" -vf 'scale=-2:640:flags=lanczos,crop=1024:640'
    done
    decode keep originals/dusk-keep.png
    decode bridge originals/dusk-budapest.png
    # Only the interiors of these shots survive the painted transitions in 33.
    decode meadow examples/33-dusk-gpu-strokes.mp4 -vf trim=start_frame=132:end_frame=234,setpts=PTS-STARTPTS
    decode valley examples/33-dusk-gpu-strokes.mp4 -vf trim=start_frame=606:end_frame=740,setpts=PTS-STARTPTS
    decode magpies examples/50-dusk-magpies-locked.mp4
    "$binary" "$work" | "$encoder" -loglevel error -f rawvideo -pix_fmt bgr24 -s 1024x640 \
        -r 24 -i - -vf fade=t=out:s=1131:n=29 -c:v libx264 -preset fast -crf 16 \
        -pix_fmt yuv420p "$work/picture.mp4"
    # Frame 697 of this cut coincides with 153.125 seconds of the performance.
    "$encoder" -loglevel error -i "$work/picture.mp4" -ss 124.083333 -i src/assets/ambient.mp3 \
        -f ffmetadata -i "$work/chapters" -map 0:v -map 1:a -map_chapters 2 -map_metadata 2 \
        -t 48.375 -c:v copy -c:a aac -b:a 192k -af afade=t=in:d=0.12,afade=t=out:st=46.375:d=2 \
        -movflags +faststart "$work/film.mp4"
    "$encoder" -loglevel error -i "$work/film.mp4" -an -frames:v 1 -q:v 2 \
        -vf "select='eq(n,60)+eq(n,208)+eq(n,364)+eq(n,453)+eq(n,632)+eq(n,885)+eq(n,1050)',scale=320:200,tile=7x1" \
        "$work/index.jpg"
    mv "$work/film.mp4" "$output"
    mv "$work/index.jpg" "${output%.mp4}.jpg"
}
time render
echo "$output"
