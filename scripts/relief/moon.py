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
"""Paint the first flight under the moon and optionally carry it into dawn."""

import argparse
from math import ceil
from pathlib import Path
from time import perf_counter

import cupy as cp
import numpy as np
import render
from counterturn import CounterDuet
from duet import CUES
from dusk_score import BASS
from gpu.strokes import GPU, kernel
from sky import Sky

PULSES = np.array(BASS) - render.CUE


class Moonlight(CounterDuet):
    def __init__(self, t, view, image, depth):
        # The full cut brings in sunlight with the meadow after two seconds.
        super().__init__(min(t, 2), view, image, depth)


class Dawn(CounterDuet):
    def __init__(self, t, view, image, depth):
        # Keep the flight clock running while delaying daylight until the grass is up.
        light = np.interp(t, PULSES[[6, 8]], [2, 6]) if t < CUES[1] else t
        super().__init__(light, view, image, depth)


def grow(cuda, pulse, night, field, hair, match=None):
    reeds, z0 = night
    meadow, z1 = field
    image = cp.empty(reeds.shape, cp.uint8)
    z = cp.empty_like(z0)
    src = cp.asarray(reeds), cp.asarray(meadow)
    args = *src, z0, z1, image, z
    if hair is None:
        cover = cp.zeros(render.SIZE, "I")
        cuda.get_function("stems")((48,), (256,), (pulse, cover))
        cuda.get_function("dawn")(render.GRID, (256,), (pulse, cover, *args))
    else:
        cuda.get_function("wash")(render.GRID, (256,), (pulse, *args))
        if match:
            sky, day, source = match
            bins = cp.zeros_like(day.bins)
            marks = cp.empty_like(day.marks)
            words = np.int32(bins.shape[-1])
            brushes = sky.marks, sky.bins, day.marks, source, marks, bins, words
            cuda.get_function("between")(
                ((day.n + 255) // 256,),
                (256,),
                (pulse, *src, *brushes, np.int32(day.n)),
            )
            near = ((z1 - 0.055) / 0.48).clip(0, 1)
            day.paint(
                (64, 40), (16, 16), (marks, bins, hair, near, near, image, image, words)
            )
            return image.get(), z
        n = 9216
        words = np.int32(n // 32)
        marks = cp.empty((n, 20), "f")
        bins = cp.zeros((40, 64, words), "I")
        cuda.get_function("sweep")(
            (n // 256,), (256,), (pulse, *src, marks, bins, words)
        )
        paint = marks, bins, hair, cp.zeros_like(z), image, image, words
        cuda.get_function("paint")((64, 40), (16, 16), paint)
    return image.get(), z


def painted(shot, depths, view, i, painter, sky=None):
    image, near, z = render.landscape(shot, depths, view)
    pair = image, image, 0, 0 if sky else 0.56, -1, None, None
    painting = painter.render(i, pair, near, near)
    if sky:
        painting = sky.paint_sky(painting, i, pair, near, near)
    return painting, z


def frames(widths, study="moon"):
    meadow = study != "moon"
    span = 2 if study in ("long-dawn", "midpoints") else 1
    path = render.CUT["EXAMPLES"] / "02-dusk-meadow.mp4"
    depths = {path: render.surface(path, stable=False)}
    painter, sky = render.Strokes(True), Sky(widths=widths)
    count = moon_frames = ceil(PULSES[6 + 2 * span] * render.FPS)
    if meadow:
        field = render.CUT["VEO"]["grass"]
        depths[field] = render.surface(field, stable=False)
        grass = render.Strokes(True)
        hair = None if study == "daybreak" else grass.hair
        match = None
        code = Path(__file__).with_name("growth.cu").read_text()
        if study == "midpoints":
            match = sky, grass, cp.zeros_like(grass.marks)
            code = (
                "#define MIDPOINT\n"
                + kernel()
                + code
                + Path(__file__).with_name("midpoint.cu").read_text()
            )
        else:
            code = GPU["CUDA"] + code
        cuda = cp.RawModule(code=code, options=("-DFIELD=1", f"-DSPAN={span}"))
        first = ceil(PULSES[6 - 2 * span] * render.FPS)
        count = ceil(CUES[2] * render.FPS)
    for i in range(count):
        t = i / render.FPS
        view = render.camera(t)
        if i < moon_frames:
            shot = ("meadow", path, i / (moon_frames - 1))
            painting, z = painted(shot, depths, view, i, painter, sky)
        if meadow and i >= first:
            shot = ("grass", field, (i - first) / (count - 1 - first))
            day = painted(shot, depths, view, i - first, grass)
            if i < moon_frames:
                beat = np.interp(t, PULSES, np.arange(len(PULSES)))
                pulse = np.float32(6 + (beat - 6) / span)
                painting, z = grow(cuda, pulse, (painting, z), day, hair, match)
            else:
                painting, z = day
        yield render.expose(
            t, view, painting, z, z, -1, None, Dawn if meadow else Moonlight
        )


def film(cut, study, cue=render.CUE):
    start = perf_counter()
    render.CACHE.mkdir(parents=True, exist_ok=True)
    silent = render.CACHE / f"{study}.mp4"
    render.CUT["encode"](cut, silent, crf=16)
    output = render.CUT["video_path"](render.CUT["EXAMPLES"], f"dusk-{study}.mp4")
    render.CUT["soundtrack"](silent, output, cue)
    print(f"{output} in {perf_counter() - start:.2f}s")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    mode = parser.add_mutually_exclusive_group()
    mode.add_argument(
        "--midpoints",
        action="store_const",
        dest="study",
        const="midpoints",
        help="Use the meadow's marks and recursively bisect the sky brushes",
    )
    mode.add_argument(
        "--long",
        action="store_const",
        dest="study",
        const="long-dawn",
        help="Paint the transition over eight pulses at the same brush speed",
    )
    mode.add_argument(
        "--paint",
        action="store_const",
        dest="study",
        const="painted-dawn",
        help="Paint the meadow and turquoise sky",
    )
    mode.add_argument(
        "--meadow",
        action="store_const",
        dest="study",
        const="daybreak",
        help="Grow the meadow before dawn",
    )
    parser.add_argument(
        "--widths",
        nargs=2,
        type=float,
        default=(5, 32),
        metavar=("MIN", "MAX"),
        help="Sky brush widths in pixels",
    )
    args = parser.parse_args()
    study = args.study or "moon"
    film(frames(args.widths, study), study)
