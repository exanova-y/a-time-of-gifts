"""Repaint a moving canvas in layers of broken colour, from washes to fine accents."""

import cv2
import numpy as np
from dusk_brush import apply, direction
from dusk_motion import HEIGHT, WIDTH, smooth, texture


class Brushwork:
    def __init__(self, rng, count, width, life):
        self.rng = rng
        self.width = width
        self.life = life
        self.marks = np.zeros((count, 8), np.float32)
        self.pigment = np.zeros((count, 3), np.float32)
        self.colors = np.zeros_like(self.pigment)
        self.first = True
        self.hairs = rng.standard_normal((256, 32), dtype=np.float32)
        self.ages = rng.uniform(0, life, count).astype(np.int32)
        self.start(np.ones(count, bool))

    def start(self, new):
        n = new.sum()
        rand = self.rng.uniform
        size = self.width * rand(0.65, 1.45, n)
        self.marks[new, 0] = rand(0, WIDTH, n)
        self.marks[new, 1] = rand(0, HEIGHT, n)
        self.marks[new, 2] = rand(-np.pi, np.pi, n)
        self.marks[new, 3] = size * rand(1.9, 4.3, n)
        self.marks[new, 4] = size
        self.marks[new, 5] = rand(-0.5, 0.5, n)
        # Lay warm and cool colours side by side, with little change in value.
        hue = rand(-1, 1, (n, 1)) * [17, 4, -20]
        tint = rand(-1, 1, (n, 1)) * [10, -10, 9]
        self.pigment[new] = hue + tint + rand(-16, 16, (n, 1))

    def advance(self, flow):
        x, y = self.marks[:, :2].T
        if flow is not None:
            ix = np.clip((x / 2).astype(int), 0, WIDTH // 2 - 1)
            iy = np.clip((y / 2).astype(int), 0, HEIGHT // 2 - 1)
            self.marks[:, :2] += flow[iy, ix] * 2
        self.ages += 1
        expired = (
            (self.ages >= self.life) | (x < 0) | (x >= WIDTH) | (y < 0) | (y >= HEIGHT)
        )
        self.ages[expired] = 0
        self.start(expired)
        return y.astype(int), x.astype(int)

    def draw(self, data, flow, paper, wash, fine, refine=False):
        source, tangent, strength = data
        pos = self.advance(flow)
        angle = self.marks[:, 2]
        weight = np.minimum(strength[pos] / 38, 1)
        delta = tangent[pos] - angle
        # Opposite travel directions have the same tangent.
        angle += np.sin(2 * delta) * 0.16 * weight
        fresh = self.ages == 0
        if self.first:
            fresh[:] = True
            self.first = False
        blend = np.where(fresh, 1.0, 0.47)[:, None]
        self.colors += blend * (source[pos] + self.pigment - self.colors)
        fade = smooth((self.life - self.ages) / 8)
        opacity = 0.83 if self.width > 2 else 0.22 + 0.64 * weight
        self.marks[:, 6] = opacity * fade * smooth(self.ages / 3)
        self.marks[:, 7] = -1.0 + 2.24 * smooth(self.ages / 10)
        marks = self.marks.copy()
        if refine:
            # Replace lost contours without stippling smooth mist and sky.
            error = np.max(np.abs(source[pos] - paper[pos]), axis=1)
            marks[:, 6] *= fine * np.clip(0.25 + weight + error / 24, 0, 1)
        else:
            marks[:, 3:5] *= 1 - 0.68 * fine
        marks[:, 3] *= 1 + 0.78 * wash
        marks[:, 4] *= 1 + 0.92 * wash
        marks[:, 6] *= 1 - (0.87 if self.width < 2 else 0.76) * wash
        apply(paper, marks, self.colors, self.hairs)


def impressionist(frames):
    rng = np.random.default_rng(133)
    layers = [
        Brushwork(rng, *spec)
        for spec in [(1650, 10, 52), (8900, 4.1, 40), (14000, 1.65, 31)]
    ]
    motion = cv2.DISOpticalFlow_create(cv2.DISOPTICAL_FLOW_PRESET_FAST)
    previous = None
    canvas = texture(rng, WIDTH, HEIGHT)[:, :, None] * 2.7
    accents = None
    for frame, wash, fine in frames:
        if fine and accents is None:
            accents = Brushwork(np.random.default_rng(612), 36500, 1.85, 44)
        gray = cv2.cvtColor(frame, cv2.COLOR_RGB2GRAY)
        small = cv2.resize(
            gray, (WIDTH // 2, HEIGHT // 2), interpolation=cv2.INTER_AREA
        )
        flow = None if previous is None else motion.calc(previous, small, None)
        if flow is not None:
            flow = cv2.GaussianBlur(flow, (0, 0), 2.5)
        previous = small
        paper = repaint(frame, gray, flow, layers, wash, fine, accents)
        yield np.clip(paper + canvas, 0, 255).astype(np.uint8)


def repaint(frame, gray, flow, layers, wash, fine, accents):
    color = cv2.addWeighted(
        frame, 1.15, cv2.cvtColor(gray, cv2.COLOR_GRAY2RGB), -0.15, 3
    )
    if wash:
        # Pick up the neighbouring pigments as a wet brush passes across the image.
        pooled = cv2.GaussianBlur(color, (0, 0), 6)
        color = cv2.addWeighted(color, 1 - 0.52 * wash, pooled, 0.52 * wash, 0)
    data = (color, *direction(gray))
    paper = cv2.GaussianBlur(color, (0, 0), 3 - 2 * fine).astype(np.float32)
    for layer in layers:
        layer.draw(data, flow, paper, wash, fine)
    if fine:
        accents.draw(data, flow, paper, wash, fine, refine=True)
    detail = np.maximum(
        smooth((data[2] - 28) / 90), smooth((gray.astype(np.float32) - 195) / 40)
    )
    paper += (color - paper) * (0.6 * detail[:, :, None])
    if wash:
        paper = cv2.addWeighted(
            paper, 1 - wash * 0.34, pooled.astype(np.float32), wash * 0.34, 0
        )
    return paper


def sweep(field, rng, t, broad, near=None, tangent=None):
    """An arcing pass of paint can begin anywhere and travel in any direction."""
    x, y = rng.uniform([0, 0], [WIDTH, HEIGHT])
    a = rng.uniform(0, np.pi * 2)
    if near is not None:
        t = 0.74 * near[int(y), int(x)] + 0.26 * t
        a = tangent[int(y), int(x)] + rng.normal(0, 0.28) + np.pi * (a > np.pi)
    length = rng.uniform(96, 248) if broad else rng.uniform(55, 192)
    radius = length * (rng.uniform(0.24, 0.45) if broad else rng.uniform(0.11, 0.27))
    bend = rng.uniform(-0.8, 0.8)
    if near is not None:
        length *= 0.78
        bend *= 1.25
    reach = int(length + 1.6 * radius)
    xs = slice(max(0, int(x) - reach), int(x) + reach)
    ys = slice(max(0, int(y) - reach), int(y) + reach)
    region = field[ys, xs]
    dy, dx = np.indices(region.shape, np.float32)
    dx += xs.start - x
    dy += ys.start - y
    s = (dx * np.cos(a) + dy * np.sin(a)) / length
    v = (dy * np.cos(a) - dx * np.sin(a)) / radius + s**2 * bend
    # Bristle bunches leave parallel trails of unequal length.
    hairs = rng.standard_normal(100).astype(np.float32)
    drag = hairs[np.clip((v * 18 + 50).astype(int), 0, 99)]
    edge = np.clip(s**4 + v**2 - 0.48 + 0.16 * drag, 0, 2)
    arrival = t + 0.13 * s + 0.09 * v**2 + 0.32 * edge + 0.03 * drag
    if near is not None:
        # Don't let a long stroke across the sky uncover the hillside too early.
        arrival += 0.68 * np.maximum(near[ys, xs] - t, 0)
    np.minimum(region, arrival, out=region)


def schedule(index, broad=False):
    rng = np.random.default_rng(700 + index)
    field = np.ones((HEIGHT, WIDTH), np.float32)
    for time in rng.uniform(0, 1, 110 if broad else 265):
        sweep(field, rng, time, broad)
    # Rank the paint times to keep the visual midpoint on the musical beat.
    order = field.ravel().argsort()
    field.ravel()[order] = np.linspace(0, 1, order.size)
    field = cv2.GaussianBlur(field, (0, 0), 3.6)
    grain = texture(rng, 110, 80) * 0.016 + texture(rng, 12, 10) * 0.022
    return np.clip(field + grain, 0.03, 0.97)


def landscapes(paths):
    from dusk_motion import BEAT, FOCUS, OVERLAP, shot

    clips = list(zip(FOCUS, paths, strict=True))
    half = BEAT // 2
    for t in range(half):
        yield shot(*clips[0], t), 0, 0
    for i in range(1, len(paths)):
        field = schedule(i)
        for t in range(-half, half):
            # Ease into each source's extra frames without freezing the zoom.
            end = t if t < 0 else OVERLAP * float(np.tanh(t / OVERLAP))
            start = t if t > 0 else OVERLAP * float(np.tanh(t / OVERLAP))
            outgoing = shot(*clips[i - 1], BEAT + end)
            incoming = shot(*clips[i], start)
            progress = (t + half) / BEAT
            mix = 0.15 * progress + 0.85 * smooth(smooth(progress))
            alpha = smooth(0.5 + (float(mix) - field) * 3.5)
            alpha = 0.74 * cv2.GaussianBlur(alpha, (0, 0), 3) + 0.26 * float(mix)
            yield cv2.blendLinear(outgoing, incoming, 1 - alpha, alpha), 0, 0
    for t in range(half, BEAT):
        yield shot(*clips[-1], t), 0, 0
