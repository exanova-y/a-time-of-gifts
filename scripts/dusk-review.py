# /// script
# requires-python = ">=3.13"
# dependencies = [
#     "av",
#     "pillow",
# ]
# ///


"""Compare five-second shots at matching times, one row per clip."""

import argparse
from pathlib import Path

import av
from PIL import Image, ImageDraw, ImageFont, ImageOps

WIDTH, HEIGHT = 320, 200
SAMPLES = (0, 24, 48, 72, 96, 119)


def sample(path):
    with av.open(str(path)) as video:
        stream = video.streams.video[0]
        if stream.average_rate != 24:
            raise ValueError(f"{path} must be 24 fps")
        frames = []
        count = 0
        for index, frame in enumerate(video.decode(stream)):
            if index in SAMPLES:
                frames.append(ImageOps.pad(frame.to_image(), (WIDTH, HEIGHT)))
            count += 1
        if count != 120:
            raise ValueError(f"{path} has {count} frames, expected 120")
        return frames


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("clips", type=Path, nargs="+")
    parser.add_argument("-o", "--output", type=Path, default=Path(".dusk/review.jpg"))
    args = parser.parse_args()
    row = HEIGHT + 36
    sheet = Image.new("RGB", (WIDTH * len(SAMPLES), row * len(args.clips)), "#171827")
    draw = ImageDraw.Draw(sheet)
    font = ImageFont.load_default(size=18)
    for i, path in enumerate(args.clips):
        if not path.is_file():
            parser.error(f"No clip at {path}. Check the ComfyUI queue.")
        draw.text((10, i * row + 8), path.stem, font=font)
        for j, frame in enumerate(sample(path)):
            sheet.paste(frame, (j * WIDTH, i * row + 36))
    args.output.parent.mkdir(parents=True, exist_ok=True)
    sheet.save(args.output, quality=92)
    print(args.output)


if __name__ == "__main__":
    main()
