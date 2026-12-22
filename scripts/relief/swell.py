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
"""Raise the surf out of the rainbow lake on strokes that climb and lean into the crest."""

import cupy as cp
import cv2
import numpy as np
import render
from backlit import Backlit
from counterturn import film
from dusk_dissolve import Separate
from dusk_glaze import ranks
from dusk_motion import X, Y
from dusk_paint import schedule
from gpu.strokes import Strokes, kernel

SURF = 3  # The dissolve from the rainbow lake into the surf.
# Radians of lean at the top of the frame, extra length and pixels of travel
# per frame for a mark at the front.
LEAN, STRETCH, SPEED = 0.95, 0.8, 2.2

# A mark draws itself from tail to head, so pointing it up paints it upward.
# Marks at the front follow arcs that bend right like the foam ridge, then
# settle into the wave's own directions as the front moves on.
CLIMB = r"""
    if (progress>=0 && m.scene>.5f) {
        float fresh = 1-ease((REACH(progress)-ORDER*order[p])/.34f);
        float up = -1.5708f + LEAN*(1-m.y/640) + .2f*sinf(.011f*m.x+6.28f*m.key);
        float turn = atan2f(sinf(up-m.angle),cosf(up-m.angle));
        sincosf(m.angle+fresh*turn,&m.dy,&m.dx);
        m.length *= 1+STRETCH*fresh;
        m.curve = -fabsf(m.curve);
        m.x += SPEED*fresh*m.dx;
        m.y += SPEED*fresh*m.dy;
    }
"""


class Rising(Separate):
    def reveal(self, frame, index, phase, melody, fine):
        frames = super().reveal(frame, index, phase, melody, fine)
        if index != SURF:
            yield from frames
            return
        # Water first, then up the face, with the middle of the swell ahead.
        field = cv2.GaussianBlur(schedule(index, broad=True), (0, 0), 10)
        order = ranks(0.28 * field + 0.72 * (1 - Y) - 0.11 * np.sin(np.pi * X))
        for f in frames:
            yield (*f[:5], order, f[6])


class Swell(Strokes):
    def __init__(self, fine):
        super().__init__(fine)
        code, anchor = kernel(), "    if(m.pressure>.01f) bin("
        if code.count(anchor) != 1:
            raise RuntimeError("The stroke painter's binning step has changed")
        defines = (f"-DLEAN={LEAN}f", f"-DSTRETCH={STRETCH}f", f"-DSPEED={SPEED}f")
        module = cp.RawModule(
            code=code.replace(anchor, CLIMB + anchor), options=("-DFIELD=1", *defines)
        )
        self.calm, self.climb = self.advance, module.get_function("advance")

    def render(self, index, frame, depth0, depth1):
        self.advance = self.climb if frame[6] == SURF else self.calm
        return super().render(index, frame, depth0, depth1)


if __name__ == "__main__":
    # render.frames builds its painter and dissolve from these two names.
    render.Strokes, render.Separate = Swell, Rising
    film("swell", Backlit)
