# /// script
# requires-python = ">=3.13,<3.14"
# dependencies = [
#     "av>=19.1.0",
#     "cupy-cuda13x==14.3.0",
#     "easydict>=1.15",
#     "einops>=0.8.2",
#     "imageio-ffmpeg>=0.8.2",
#     "numba>=0.68.1",
#     "numpy>=2.5.5",
#     "opencv-python-headless>=5.1.0.95",
#     "torch==2.12.0",
#     "torchvision==0.27.0",
#     "tqdm>=4.70.2",
# ]
#
# [tool.uv.sources]
# torch = { index = "cu130" }
# torchvision = { index = "cu130" }
#
# [[tool.uv.index]]
# name = "cu130"
# url = "https://download.pytorch.org/whl/cu130"
# explicit = true
# ///
"""The moon and reeds through the first flight, with varied sky brushes."""

import argparse
from math import ceil
from time import perf_counter

import render
from counterturn import CounterDuet
from duet import CUES
from sky import Sky


class Moonlight(CounterDuet):
    def __init__(self, t, view, image, depth):
        # The full cut brings in sunlight with the meadow after two seconds.
        super().__init__(min(t, 2), view, image, depth)


def frames(widths):
    path = render.CUT["EXAMPLES"] / "02-dusk-meadow.mp4"
    depths = {path: render.surface(path, stable=False)}
    painter, sky = render.Strokes(True), Sky(widths=widths)
    count = ceil(CUES[1] * render.FPS)
    for i in range(count):
        t = i / render.FPS
        view = render.camera(t)
        shot = ("meadow", path, i / (count - 1))
        image, near, z = render.landscape(shot, depths, view)
        pair = image, image, 0, 0, -1, None, None
        reeds = painter.render(i, pair, near, near)
        painting = sky.paint_sky(reeds, i, pair, near, near)
        yield render.expose(t, view, painting, z, z, -1, None, Moonlight)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--widths",
        nargs=2,
        type=float,
        default=(5, 32),
        metavar=("MIN", "MAX"),
        help="Sky brush widths in pixels",
    )
    args = parser.parse_args()
    start = perf_counter()
    render.CACHE.mkdir(parents=True, exist_ok=True)
    silent = render.CACHE / "moon.mp4"
    render.CUT["encode"](frames(args.widths), silent, crf=16)
    output = render.CUT["video_path"](render.CUT["EXAMPLES"], "dusk-moon.mp4")
    render.CUT["soundtrack"](silent, output, render.CUE)
    print(f"{output} in {perf_counter() - start:.2f}s")
