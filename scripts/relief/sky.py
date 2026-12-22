"""Broad, wind-aligned marks for the sky above the moonlit reeds."""

import cupy as cp
import cv2
import numpy as np
from gpu.strokes import Strokes, kernel

# Change the footprint just before binning. The persistent angle and size
# stay untouched when a mark follows a reed or switches to the next shot.
SKY = r"""
    if (m.scene < .5f && m.depth < .16f) {
        float sky = 1-ease((m.depth-.028f)/.132f);
        sky *= ease((src[3*p+2]-85.f)/46.f);
        sky *= 1-ease((src[3*p]-178.f)/45.f);
        float mass = size>2 ? 1.f : .35f;
        float spread = sky * mass * (BREADTH-1.f);
        float wind = .11f + .13f*sinf(m.y*.019f + m.x*.003f);
        float angle = wind + .54f*sinf(m.angle-wind);
#ifdef MIN_WIDTH
        // Tie the variation to a mark's birth so its bristles travel together.
        unsigned seed = (i+1)*2654435761u + (frame-int(m.age))*747796405u;
        float pick = rnd(seed);
        float rank = i<1650 ? .54f+.46f*pick : size>2 ? pick*pick : .26f*pick*pick;
        float width = .5f*(MIN_WIDTH+(MAX_WIDTH-MIN_WIDTH)*rank);
        float length = width*(1.8f+2.7f*rnd(seed));
        angle = wind + (.87f-.58f*rank)*sinf(m.angle-wind);
        m.width += sky*(width-m.width);
        m.length += sky*(length-m.length);
        m.pressure *= 1-sky*(size<2 ? .14f : .12f*rnd(seed));
#else
        m.width *= 1+spread;
        m.length *= 1+1.14f*spread;
        m.pressure *= 1-sky*(size<2 ? .67f : i<1650 ? .08f : .17f);
#endif
        float turn = atan2f(sinf(2*(angle-m.angle)),cosf(2*(angle-m.angle)));
        sincosf(m.angle+.5f*sky*turn,&m.dy,&m.dx);
    }
"""


def brush(breadth, widths):
    code = kernel()
    anchor = "    if(m.pressure>.01f) bin("
    if code.count(anchor) != 1:
        raise RuntimeError("The stroke painter's binning step has changed")
    options = ("-DFIELD=1", f"-DBREADTH={float(breadth)}f")
    if widths:
        lo, hi = widths
        if not 0 < lo <= hi:
            raise ValueError("Sky stroke widths must be positive and ordered")
        options += (f"-DMIN_WIDTH={float(lo)}f", f"-DMAX_WIDTH={float(hi)}f")
    module = cp.RawModule(code=code.replace(anchor, SKY + anchor), options=options)
    return module.get_function("advance")


class Sky(Strokes):
    def __init__(self, breadth=2.7, *, widths=None):
        super().__init__(True)
        self.advance = brush(breadth, widths)

    def paint_sky(self, original, index, pair, depth0, depth1):
        broad = self.render(index, pair, depth0, depth1)
        # Keep the original marks around the moon, reeds and horizon.
        red, _, blue = cv2.split(pair[0].astype("f"))
        keep = np.maximum((red - 185) / 33, (126 - blue) / 37)
        keep = np.maximum(keep, (depth0 - 7) / 27).clip(0, 1)
        keep = cv2.dilate(keep, np.ones((13, 13), np.uint8))
        mask = cv2.GaussianBlur(keep, (0, 0), 5)[:, :, None]
        return np.rint(broad * (1 - mask) + original * mask).astype("uint8")
