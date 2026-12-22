"""Paint separate moving layers so a depth-ordered reveal never mixes their motion."""

import cv2
import numpy as np
from dusk_light import twilight, valley
from dusk_motion import BEAT, HEIGHT, OVERLAP, WIDTH, read_clip, smooth
from dusk_paint import sweep
from dusk_score import progress


def ranks(values):
    order = values.ravel().argsort()
    result = np.empty(values.size, np.float32)
    result[order] = np.linspace(0, 1, order.size)
    return result.reshape(values.shape)


def arrivals(index, depth):
    # Hold a single depth field through each dissolve. Changing it could uncover
    # a patch of foreground, then cover it again as a wave or reed moves.
    rng = np.random.default_rng(700 + index)
    near = ranks(cv2.GaussianBlur(depth, (0, 0), 6))
    dy, dx = np.gradient(cv2.GaussianBlur(near, (0, 0), 15))
    tangent = np.arctan2(-dx, dy)
    field = np.full((HEIGHT, WIDTH), 2, np.float32)
    for time in rng.uniform(0, 1, 460):
        sweep(field, rng, time, False, near, tangent)
    # Equal areas on either side of the midpoint put the reveal on the bass note.
    return 0.11 + 0.78 * ranks(cv2.GaussianBlur(field, (0, 0), 2.1))


def uncover(outgoing, incoming, field, p):
    alpha = smooth(0.5 + (p - field) / 0.22)
    alpha = 0.64 * alpha + 0.36 * cv2.GaussianBlur(alpha, (0, 0), 9)
    # Soften only the wet edge. Detail stays intact behind the bristles.
    wet = 4 * alpha * (1 - alpha)
    edge = cv2.GaussianBlur(incoming, (0, 0), 4)
    color = cv2.blendLinear(incoming, edge, 1 - wet, wet)
    return cv2.blendLinear(outgoing, color, 1 - alpha, alpha)


class Glaze:
    def __init__(self, canvas, depth_maps):
        self.canvas = canvas
        self.depth_maps = depth_maps
        self.layers = {}

    def paint(self, image, scene, path, xy, phase, u):
        if scene == "meadow":
            return twilight(image, u)
        fine = {"grass": 0.56, "rainbow": 0.68}.get(scene, 0)
        if scene not in self.layers:
            depth = self.depth_maps(zip(read_clip(path)))
            self.layers[scene] = self.canvas(bool(fine), "oil"), depth, 0
        painter, depth, i = self.layers[scene]
        pos = phase * (len(depth) - 1)
        j = min(int(pos), len(depth) - 2)
        near = cv2.addWeighted(depth[j], 1 - (pos - j), depth[j + 1], pos - j, 0)
        rays = cv2.resize(xy, (512, 320)) * 0.5
        near = cv2.remap(near, rays, None, cv2.INTER_LINEAR)
        if not i:
            # Use a short median around the incoming view to suppress spray.
            middle = np.median(depth[j : j + 13], axis=0).astype(np.float32)
            self.entry = cv2.remap(middle, xy * 0.5, None, cv2.INTER_LINEAR)
        if scene == "river":
            image = valley(image, u)
        self.layers[scene] = painter, depth, i + 1
        return painter.render(i, (image, 0, fine), near)

    def reveal(self, frame, index, phase, melody, fine):
        field = None
        for tick, mix in zip(phase, progress(phase, melody), strict=True):
            t = (float(tick) - 0.5) * BEAT
            edge = OVERLAP * float(np.tanh(t / OVERLAP))
            outgoing = frame(index - 1, min(t, edge), from_end=True)
            incoming = frame(index, max(t, edge))
            if field is None:
                field = arrivals(index, self.entry)
            yield uncover(outgoing, incoming, field, float(mix)), 0, fine[index]
