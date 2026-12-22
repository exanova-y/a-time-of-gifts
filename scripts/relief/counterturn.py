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
"""Turn the three magpies of 57 against their own flight, on a new axis in each landscape."""

import argparse
from time import perf_counter

import numpy as np
import render
from dusk_score import BASS, CUE
from magpies import bird, unit
from sky import Sky

# Leader's route: bass note, horizontal and vertical place in the frame, distance.
# The direction reverses as each new painting arrives, on notes 4, 12, 20 and 24.
ROUTE = np.array(
    [
        (0, -0.55, 0.06, 2.60),
        (1, -0.35, -0.02, 2.35),
        (2.5, -0.08, -0.14, 1.95),
        (4, 0.20, -0.19, 1.65),
        (5.5, 0.29, -0.05, 1.55),
        (7, 0.11, 0.08, 1.40),
        (8, -0.15, 0.05, 1.45),
        (9, -0.29, -0.07, 1.65),
        (10, -0.20, -0.18, 1.85),
        (11, 0.02, -0.15, 1.90),
        (12, 0.22, -0.03, 1.80),
        (13.5, 0.19, 0.09, 1.50),
        (15, -0.05, 0.10, 1.35),
        (16.5, -0.24, -0.02, 1.45),
        (18, -0.12, -0.16, 1.75),
        (20, 0.15, -0.18, 1.80),
        (21, 0.27, -0.04, 1.55),
        (22, 0.06, 0.09, 1.25),
        (23, -0.21, 0.06, 1.25),
        (24, -0.30, -0.07, 1.50),
        (25.5, -0.12, -0.15, 1.45),
        (27, 0.16, -0.06, 1.35),
        (28.5, 0.21, 0.09, 1.60),
        (30, 0.02, 0.08, 2.20),
        (32.5, -0.10, -0.08, 3.60),
    ]
)
# One full turn per landscape phrase: middle note, then its axis in the bird's
# body, along the beak, down and across the wings.
ROLL, YAW, PITCH = np.eye(3)
TURNS = [
    (1.7, ROLL),
    (5.5, PITCH),
    (9.5, PITCH),
    (13.5, YAW),
    (17.5, YAW),
    (21.5, ROLL),
    (25.5, unit(ROLL + YAW + PITCH)),
    (29.5, unit(ROLL + YAW + PITCH)),
]
LENGTH = 1.7  # Notes from the start of a turn to its end.
OFFSETS = np.array([(0, 0, 0), (-0.16, 0.11, 0.18), (0.16, -0.10, 0.14)])


def curvature(x, y):
    """Second derivatives of the natural cubic spline, so no turn has a kink."""
    h = np.diff(x)
    n = len(x)
    a, b = np.eye(n), np.zeros_like(y)
    for i in range(1, n - 1):
        a[i, i - 1 : i + 2] = h[i - 1], 2 * (h[i - 1] + h[i]), h[i]
        b[i] = 6 * ((y[i + 1] - y[i]) / h[i] - (y[i] - y[i - 1]) / h[i - 1])
    return np.linalg.solve(a, b)


NOTES, PLACES = ROUTE[:, 0], ROUTE[:, 1:]
BEND = curvature(NOTES, PLACES)


def path(note, k):
    note = note - 0.26 * k
    i = int(np.clip(np.searchsorted(NOTES, note) - 1, 0, len(NOTES) - 2))
    h = NOTES[i + 1] - NOTES[i]
    a, b = (NOTES[i + 1] - note) / h, (note - NOTES[i]) / h
    x, y, z = a * PLACES[i] + b * PLACES[i + 1]
    if 0 <= b <= 1:
        x, y, z = (x, y, z) + h * h / 6 * (
            (a**3 - a) * BEND[i] + (b**3 - b) * BEND[i + 1]
        )
    x, y, z = (x, y, z) + OFFSETS[k]
    y += 0.012 * np.sin(1.3 * note + 2 * k)
    # Places are fractions of the frame width as the camera of 57 sees it.
    return np.array([x * z, y * z, z]) * [1024 / 1140, 1024 / 1140, 1]


def spin(axis, angle):
    x, y, z = axis
    skew = np.array([[0, -z, y], [z, 0, -x], [-y, x, 0]])
    return np.eye(3) + np.sin(angle) * skew + (1 - np.cos(angle)) * skew @ skew


def frame(note, k):
    """Body axes along the flight, and the rate at which the path itself turns."""
    before, here, after = (path(note + d, k) for d in (-0.12, 0, 0.12))
    forward = unit(after - before)
    span = unit(np.cross(forward, [0, 1, 0]))
    axes = np.array([forward, np.cross(span, forward), span])
    bend = np.cross(unit(here - before), unit(after - here)) / 0.12
    return here, axes, bend


def against(axis, note, k):
    """The sense of rotation that opposes the way the path is curving."""
    _, axes, bend = frame(note, k)
    curve = axes @ bend
    # The beak points along the path, so a roll opposes the bank of the turn.
    curve[0] = curve[1]
    return -1 if axis @ curve > 0 else 1


SENSE = {(j, k): against(a, n, k) for j, (n, a) in enumerate(TURNS) for k in range(3)}


def attitude(note, k, pair=False):
    """Extra rotation in the body's own axes, and how far the wings are held open."""
    for j, (middle, axis) in enumerate(TURNS):
        length = 2.8 if pair else LENGTH
        delay = 0.5 + 0.3 * (k - 0.5) if pair else 0.3 * (k - 1)
        u = (note - middle - delay) / length + 0.5
        if 0 < u < 1:
            eased = u**3 * (10 - 15 * u + 6 * u * u)
            if pair:
                eased = u * u * (3 - 2 * u)
            return spin(axis, SENSE[j, k] * 2 * np.pi * eased), np.sin(np.pi * u) ** 0.7
    return np.eye(3), 0


def trio(t):
    """Each bird's place, triangles, pigments and feather thinness."""
    note = np.interp(t + CUE, BASS, np.arange(len(BASS)))
    note += min(0, t) + max(0, t + CUE - BASS[-1])
    for k in range(3):
        here, axes, bend = frame(note, k)
        turn, open_wings = attitude(note, k)
        beat = note - 0.047 * k
        effort = np.clip(0.5 + 1.25 * np.sin(np.pi * beat), 0, 1) * (1 - open_wings)
        mesh, color = bird(6 * np.pi * beat, effort, thin := [])
        # Lean into the curve between turns, as a bird does.
        lean = spin(ROLL, np.clip(1.5 * (axes @ bend)[1], -0.9, 0.9) + 0.35)
        yield here, here + 0.074 * (mesh @ turn.T @ lean.T @ axes), color, thin


def flock(t):
    parts, pigments = [], []
    for here, world, color, _ in trio(t):
        a, b, c = world.transpose(1, 0, 2)
        normal = np.cross(b - a, c - a)
        normal /= np.maximum(1e-10, np.linalg.norm(normal, axis=1, keepdims=True))
        light = abs(normal @ [0.35, -0.86, 0.36])
        haze = np.clip(0.085 * (here[2] - 1.2), 0.016, 0.23)
        sky = [91, 93, 153] + np.clip((t - 2) / 4, 0, 1) * np.array([122, 110, 34])
        pigments.append(
            color * (0.71 + 0.28 * light[:, None]) * (1 - haze) + sky * haze
        )
        parts.append(world)
    vertices = np.concatenate(parts).reshape(-1, 3).astype("f")
    faces = np.arange(len(vertices), dtype="i").reshape(-1, 3)
    return vertices, faces, np.concatenate(pigments).astype("uint8")


class CounterDuet(render.Flight):
    translucent = True

    def drift(self, note):
        # Move the framing at each handoff without turning the birds
        # when the camera overtakes them.
        first, last, entry, exit_shift = [
            (0, 8, -0.03, -0.73),
            (12, 20, 0.515, 0.615),
            (24, 28, -0.411, 0.50),
        ][self.index // 2]
        shift = entry * max(0, 1 - (note - first) / 1.5) ** 2
        shift += exit_shift * max(0, 1 - (last - note) / 1.8) ** 2
        return shift * 1024 / 1140

    def pose(self, t, k, note):
        turn, spread = attitude(note, k, self.pair)
        if self.pair:
            p, axes, _ = super().pose(t, k, note)
        else:
            p, axes, bend = frame(note, k)
            p[0] += self.drift(note) * p[2]
            lean = spin(ROLL, np.clip(1.5 * (axes @ bend)[1], -0.9, 0.9) + 0.35)
            axes = lean.T @ axes
        return p, turn.T @ axes, spread


def film(study, formation=None, sky=None):
    start = perf_counter()
    render.flock = flock
    paths, depths = render.sources()
    silent = render.CACHE / f"{study}.mp4"
    frames = render.frames(paths, depths, start, formation, sky)
    render.CUT["encode"](frames, silent, crf=17)
    output = render.CUT["video_path"](render.CUT["EXAMPLES"], f"dusk-{study}.mp4")
    render.CUT["soundtrack"](silent, output, CUE)
    print(f"{output} in {perf_counter() - start:.2f}s")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--duet", action="store_true", help="Add circling pairs")
    parser.add_argument("--sky", action="store_true", help="Duets with a broader sky")
    args = parser.parse_args()
    if args.sky:
        film("broad-sky", CounterDuet, Sky())
    elif args.duet:
        film("counterduet", CounterDuet)
    else:
        film("counterturn")
