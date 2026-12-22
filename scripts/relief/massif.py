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
"""Vary the brush across the mountains, broadest where a slope keeps one colour."""

from math import ceil

import cupy as cp
import cv2
import numpy as np
import render  # Puts scripts/ on the import path.
from counterturn import CounterDuet
from duet import CUES
from dusk_brush import direction
from gpu.strokes import Strokes, kernel
from moon import PULSES, film, painted

# Half-widths in pixels. ROOM is the share of the open slope one mark may span.
SMALL, LARGE, ROOM = 2.5, 21.0, 0.55
SETTLE = 48

# `slope` holds the distance to the nearest change of colour and the direction
# of the broad shading. Sizes come from the mark's own key so they never flicker.
BROAD = r"""
    if (m.scene<.5f) {
        float2 open = slope[p];
        float calm = ease((open.x-3)/13)*(1-ease((m.depth-.19f)/.09f));
        unsigned seed = unsigned(m.key*16777216.f)*2654435761u+i+1;
        rnd(seed);
        float pick = rnd(seed), keep = rnd(seed);
        // Patches of the hillside favour the big brush, others the small one.
        float patch = .5f+.5f*sinf(.017f*m.x+.008f*m.y)*sinf(.023f*m.y-.006f*m.x+1.3f);
        bool mass = i<1650;
        float rank = mass ? .3f+.7f*pick : pick*pick*pick*(.35f+.65f*patch);
        float width = fminf(SMALL+(LARGE-SMALL)*rank, fmaxf(SMALL,ROOM*open.x));
        float length = width*(1.7f+1.9f*rnd(seed))+4;
        float lean = open.y+.7f*(rnd(seed)-.5f);
        m.angle += calm*.2f*sinf(2*(lean-m.angle));
        sincosf(m.angle,&m.dy,&m.dx);
        if (size>2) {
            m.width += calm*(width-m.width);
            m.length += calm*(length-m.length);
        }
        // Thin the small marks on top, or they bury the broad ones.
        float share = mass ? 1 : size>2 ? .22f+.3f*(1-patch) : .05f+.17f*(1-patch);
        if (keep>share) m.pressure *= 1-calm;
    }
"""


def brush():
    code = kernel()
    entry, anchor = (
        'extern "C" __global__ void advance(',
        "    if(m.pressure>.01f) bin(",
    )
    if code.count(anchor) != 1 or code.count(entry) != 1:
        raise RuntimeError("The stroke painter's binning step has changed")
    code = code.replace(entry, "__device__ float2 slope[640*1024];\n" + entry)
    sizes = (f"-DSMALL={SMALL}f", f"-DLARGE={LARGE}f", f"-DROOM={ROOM}f")
    return cp.RawModule(
        code=code.replace(anchor, BROAD + anchor), options=("-DFIELD=1", *sizes)
    )


class Massif(Strokes):
    def __init__(self, fine):
        super().__init__(fine)
        self.module = brush()
        self.advance = self.module.get_function("advance")
        self.slope = cp.ndarray((640, 1024, 2), "f", self.module.get_global("slope"))
        self.room = None

    def render(self, index, frame, depth0, depth1):
        lab = cv2.cvtColor(frame[0], cv2.COLOR_RGB2LAB).astype("f")
        mean = cv2.GaussianBlur(lab, (0, 0), 6)
        spread = cv2.GaussianBlur(lab * lab, (0, 0), 6) - mean * mean
        flat = np.sqrt(spread.sum(axis=2).clip(0)) < 13
        room = cv2.distanceTransform(flat.astype("uint8"), cv2.DIST_L2, 5)
        # Ease the boundary over a few frames so passing reeds do not pop marks.
        self.room = room if self.room is None else 0.7 * self.room + 0.3 * room
        angle, _ = direction(cv2.GaussianBlur(mean[:, :, 0], (0, 0), 7))
        self.slope[...] = cp.asarray(np.stack((self.room, angle), axis=2), dtype="f")
        return super().render(index, frame, depth0, depth1)


def frames(first, last):
    path = render.CUT["VEO"]["grass"]
    depths = {path: render.surface(path, stable=False)}
    painter = Massif(True)
    # Hold the first frame until the marks have turned to follow the slopes.
    for n in range(SETTLE + last - first):
        i = first + max(0, n - SETTLE)
        t = i / render.FPS
        view = render.camera(t)
        shot = ("grass", path, (i - first) / (last - 1 - first))
        painting, z = painted(shot, depths, view, n, painter)
        if n < SETTLE:
            continue
        yield render.expose(t, view, painting, z, z, -1, None, CounterDuet)


if __name__ == "__main__":
    # The mountains alone, on the bass notes they span in 65.
    first, last = (ceil(t * render.FPS) for t in (PULSES[4], CUES[2]))
    film(frames(first, last), "massif", render.CUE + first / render.FPS)
