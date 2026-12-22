"""Forward camera travel and a wet-brush reveal for the five Dusk video shots."""

from functools import lru_cache

import av
import cv2
import numpy as np
from dusk_weather import field_light, foreground, weather

WIDTH, HEIGHT = 1024, 640
FPS, BEAT, OVERLAP = 24, 72, 15
FOCUS = {
    "meadow": (0.47, 0.59),
    "grass": (0.36, 0.43),
    "rainbow": (0.56, 0.44),
    "surf": (0.56, 0.45),
    "river": (0.44, 0.31),
}
Y, X = np.mgrid[0:HEIGHT, 0:WIDTH].astype(np.float32)
X /= WIDTH
Y /= HEIGHT


def smooth(value):
    a = np.clip(value, 0, 1)
    return a * a * (3 - 2 * a)


def texture(rng, width, height):
    noise = rng.standard_normal((height, width), dtype=np.float32)
    return cv2.resize(noise, (WIDTH, HEIGHT), interpolation=cv2.INTER_CUBIC)


def brush(index):
    """Time of first paint contact at each pixel, including loose bristle tips."""
    rng = np.random.default_rng(90 + index)
    bend = (-0.17, 0.13, -0.11, 0.19)[index - 1] * (X - 0.5)
    bend += 0.055 * np.sin(4 * X + index + Y * 3) + texture(rng, 4, 6) * 0.009
    track = (Y + bend) * 7.5
    hairs = cv2.remap(
        texture(rng, 5, HEIGHT),
        X * WIDTH,
        (Y + bend) * HEIGHT,
        cv2.INTER_LINEAR,
        borderMode=cv2.BORDER_REFLECT,
    )
    track += hairs * 0.018
    start = np.full_like(X, 1.0)
    for lane in range(-1, 10):
        offset = 0.075 * abs(lane - 3.5) + 0.11 * ((lane + index) % 2)
        distance = np.abs(track - lane + 0.11 * np.sin(6 * X + lane))
        # A round brush belly deposits pigment before the dry outer hairs.
        contact = offset + X * rng.uniform(0.4, 0.51)
        contact += 0.32 * distance**3 + 0.27 * smooth((distance - 0.46) * 6)
        start = np.minimum(start, contact)
    start += hairs * 0.029 + 0.007 * texture(rng, 48, HEIGHT)
    return np.clip(start, 0.05, 0.91)


def paint(previous, incoming, start, progress):
    age = progress - start
    coverage = smooth((age + 0.026) / 0.06)
    edge = np.exp(-((age - 0.018) ** 2) * 120)
    pigment = cv2.GaussianBlur(incoming, (0, 0), 9, sigmaY=1.7)
    wet = cv2.blendLinear(incoming, pigment, 1 - edge, edge)
    layer = cv2.blendLinear(previous, wet, 1 - coverage, coverage)
    return cv2.add(layer, cv2.cvtColor((edge * 14).astype("uint8"), cv2.COLOR_GRAY2RGB))


def camera(scene, frame, t):
    # A push through the cut, then a slower glide through the landscape.
    u = (t + OVERLAP) / (BEAT + 2 * OVERLAP)
    if scene == "meadow":
        u = t / (BEAT + OVERLAP)
    entry = 1 - (1 - min(u * 3, 1)) ** 3
    exit_speed = max(0, (t - 44) / 43) ** 2 if scene != "river" else 0
    zoom = 1 + 0.16 * entry + 0.22 * u + 0.94 * exit_speed
    # On the ground plane inverse distance grows towards the bottom of frame.
    _, y = FOCUS[scene]
    depth = np.maximum(Y - y, 0) * (0.38 * u + 0.64 * exit_speed)
    return project(scene, frame, zoom, depth)


def travel(scene, frame, t):
    # Keep the horizon fixed. A step carries nearby ground past the camera
    # while distant features stay still under the wash.
    if scene == "surf":
        return camera(scene, frame, min(t, 44))
    _, horizon = FOCUS[scene]
    stride = float(smooth(t / BEAT))
    ground = np.maximum(Y - horizon, 0)
    depth = ground * stride * (0.32 if scene == "river" else 0.62)
    # The hillside into the wave is the one remaining camera push.
    push = max(0, (2 * t - BEAT - 44) / 43) ** 2 if scene == "rainbow" else 0
    return project(scene, frame, 1 + 0.94 * push, depth + ground * 0.64 * push)


def project(scene, frame, zoom, depth):
    x, y = FOCUS[scene]
    scale = 1 / (zoom + depth)
    sx = x + (X - x) * scale
    sy = y + (Y - y) * scale
    return cv2.remap(
        frame,
        sx * WIDTH,
        sy * HEIGHT,
        cv2.INTER_LINEAR,
        borderMode=cv2.BORDER_REPLICATE,
    )


def fit_frame(frame):
    rgb = frame.to_ndarray(format="rgb24")
    if (frame.width, frame.height) == (1280, 720):
        # Keep the full vertical field of the Veo takes in the 16:10 cut.
        return cv2.resize(rgb[:, 64:-64], (WIDTH, HEIGHT), interpolation=cv2.INTER_AREA)
    return rgb


@lru_cache(maxsize=2)
def read_clip(path):
    with av.open(str(path)) as video:
        return [fit_frame(f) for f in video.decode(video=0)]


@lru_cache(maxsize=2)
def displacement(path, i):
    a, b = read_clip(path)[i : i + 2]
    gray = [cv2.cvtColor(f, cv2.COLOR_RGB2GRAY) for f in (a, b)]
    flow = cv2.DISOpticalFlow_create(cv2.DISOPTICAL_FLOW_PRESET_FAST)
    return flow.calc(*gray, None), flow.calc(*reversed(gray), None)


def walking_frame(path, t):
    # Leave a few source frames for each dissolve and use the rest during the walk.
    return interpolate(path, (t + OVERLAP / 2) / (BEAT + OVERLAP))


def interpolate(path, phase):
    frames = read_clip(path)
    pos = (len(frames) - 1) * np.clip(phase, 0, 1)
    i = min(int(pos), len(frames) - 2)
    a = float(pos - i)
    forward, backward = displacement(path, i)

    def move(frame, flow, fraction):
        x = X * WIDTH - fraction * flow[:, :, 0]
        y = Y * HEIGHT - fraction * flow[:, :, 1]
        return cv2.remap(frame, x, y, cv2.INTER_LINEAR, borderMode=cv2.BORDER_REPLICATE)

    # Align passing grass tips before blending to avoid doubled edges in slow motion.
    left = move(frames[i], forward, a)
    right = move(frames[i + 1], backward, 1 - a)
    return cv2.addWeighted(left, 1 - a, right, a, 0)


def lake_depth(path, depth_maps):
    # The viewpoint in this take is nearly fixed. A shared surface keeps the
    # shore from breathing as reflections on the water change between frames.
    depth = np.median(depth_maps(zip(read_clip(path))), axis=0).astype(np.float32)
    near = cv2.GaussianBlur(depth, (0, 0), 10)
    return 0.32 + 0.68 * cv2.resize(near, (WIDTH, HEIGHT)) / 255


def cross_lake(frame, t, lake):
    x, y = FOCUS["rainbow"]
    distance = 0.57 * (t + OVERLAP / 2) / (BEAT + OVERLAP)
    # Invert the perspective projection at the source pixel's depth.
    near = lake
    for _ in range(4):
        sx = (X + (x - X) * distance * near) * WIDTH
        sy = (Y + (y - Y) * distance * near) * HEIGHT
        near = 0.5 * (near + cv2.remap(lake, sx, sy, cv2.INTER_LINEAR))
    return cv2.remap(frame, sx, sy, cv2.INTER_LINEAR, borderMode=cv2.BORDER_REPLICATE)


def shot(name, path, t, extended=False, treatment=None, lake=None):
    if treatment == "walk" and name in ("grass", "rainbow"):
        frame = walking_frame(path, t)
        return (
            cross_lake(frame, t, lake)
            if name == "rainbow" and lake is not None
            else frame
        )
    frames = read_clip(path)
    start = 0 if name == "meadow" else -OVERLAP
    end = BEAT - 1 if name == "river" else BEAT + OVERLAP
    u = (t - start) / (end - start)
    # Keep the cloud bank in view for the entire shot at half speed.
    phase = 0.45 + 0.5 * u if name == "river" else u
    pos = (len(frames) - 1) * phase
    i = int(pos)
    a = pos - i
    frame = cv2.addWeighted(frames[i], 1 - a, frames[min(i + 1, len(frames) - 1)], a, 0)
    move = travel if extended else camera
    if treatment == "field" and name in ("grass", "rainbow"):
        return move(name, field_light(name, frame, X, Y, phase), t)
    if name in ("rainbow", "river"):
        frame = weather(name, frame, X, Y, phase, sunlight=extended)
        return foreground(name, move(name, frame, t), X, Y, u)
    return move(name, frame, t)


def render(paths):
    clips = list(zip(FOCUS, paths, strict=True))
    for i, clip in enumerate(clips):
        if i:
            contact = brush(i)
            for t in range(-OVERLAP, OVERLAP):
                outgoing = shot(*clips[i - 1], BEAT + t)
                incoming = shot(*clip, t)
                yield paint(outgoing, incoming, contact, (t + OVERLAP) / (2 * OVERLAP))
        first = OVERLAP if i else 0
        last = BEAT if i == len(clips) - 1 else BEAT - OVERLAP
        for t in range(first, last):
            yield shot(*clip, t)
