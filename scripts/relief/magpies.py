"""A magpie in body coordinates. X points to the beak, Y down, Z across the wings."""

from math import cos, exp, pi, sin

import numpy as np
from dusk_score import BASS, CUE

INK = (21, 22, 36)
IVORY = (247, 242, 222)
BLUE = (24, 49, 83)


def body():
    triangles, colors = [], []

    def egg(center, radius, color):
        a, b = np.mgrid[0:pi:9j, 0 : 2 * pi : 13j]
        points = np.stack(
            [np.cos(a), np.sin(a) * np.sin(b), np.sin(a) * np.cos(b)], axis=2
        )
        points = center + radius * points
        for r in range(8):
            for c in range(12):
                patch = points[r : r + 2, c : c + 2].reshape(4, 3)
                triangles.extend(patch[[[0, 1, 2], [2, 1, 3]]])
                colors.extend([color, color])

    egg([-0.055, 0, 0], [0.39, 0.146, 0.142], INK)
    egg([-0.11, 0.063, 0], [0.223, 0.109, 0.133], IVORY)
    egg([0.258, -0.083, 0], [0.154, 0.129, 0.127], INK)
    for side in (-1, 1):
        root = [0.36, -0.11, side * 0.063]
        tip = [0.578, -0.059, 0]
        triangles.extend(
            [[tip, root, [0.345, -0.15, 0]], [tip, root, [0.36, -0.024, 0]]]
        )
        colors.extend([INK, INK])
        egg([0.307, -0.11, side * 0.117], [0.014] * 3, (174, 165, 123))
    return triangles, colors


BODY, TONES = body()


def bird(phase, effort, transmission=None):
    triangles, colors = BODY.copy(), TONES.copy()
    if transmission is not None:
        transmission.extend([0.0] * len(triangles))

    def vane(root, tip, half_width, tone, thin=0.0):
        a, b = np.array(root), np.array(tip)
        w = np.array(half_width)
        mid = a + 0.68 * (b - a)
        triangles.extend(
            [[a - w, a + w, mid + w], [mid + w, mid - w, a - w], [mid - w, mid + w, b]]
        )
        colors.extend([tone] * 3)
        if transmission is not None:
            transmission.extend([0.57 * thin, 0.78 * thin, thin])

    for k in range(-4, 5):
        vane(
            [-0.25, 0.018, k * 0.018],
            [-1.41 + 0.028 * k * k, 0.046 + 0.045 * cos(phase) * effort, k * 0.05],
            [0, 0.007, 0.037],
            (18, 51 + 3 * k, 62 + 3 * k),
        )

    for side in (-1, 1):
        arm = 0.21 + effort * 0.94 * sin(phase)
        hand = 0.13 + effort * 1.16 * sin(phase - 0.65)
        flex = effort * max(0, cos(phase))
        wrist = np.array([0.16 - 0.14 * flex, -0.47 * sin(arm), side * 0.47 * cos(arm)])
        for k in range(12):
            f = k / 11
            root = wrist + [-0.31 * f, 0, 0]
            span = 0.66 * (1 - 0.56 * f**2 - 0.17 * max(0, 1 - 6 * f))
            tip = root + [
                0.04 - 0.29 * f - 0.18 * flex,
                -span * sin(hand),
                side * span * cos(hand),
            ]
            vane(
                root,
                tip,
                [0.038, 0.002 * k, 0],
                BLUE if k < 3 else (24, 45 + 2 * k, 69 + 2 * k),
                0.54 - 0.15 * f,
            )
            if k >= 2:
                vane(
                    root,
                    root + 0.49 * (tip - root),
                    [0.039, -0.014, 0.012 * side],
                    IVORY,
                    0.26,
                )
        for k in range(11):
            f = k / 10
            root = [0.18 - 0.48 * f, -0.083, 0.065 * side]
            tip = wrist + [-0.47 * f, 0.03 * f, 0]
            vane(root, tip, [0.058, 0.004, 0], INK if k < 2 or k > 7 else IVORY, 0.16)
    return np.array(triangles), np.array(colors)


def unit(x):
    return x / max(1e-9, np.linalg.norm(x))


# Time of crossing, direction, distance of the leader, centre height, duration.
PASSES = [
    (3.8, 1, 2.48, -0.21, 6.1),
    (14.45, -1, 1.88, -0.058, 6.6),
    (26.3, 1, 1.34, -0.08, 5.7),
]


def flight(t, k, crossing):
    center, direction, distance, height, duration = crossing
    spacing = 1.58 if direction < 0 else 0.72
    u = (t - center - k * spacing) / duration
    seed = k * 2.3 + center
    z = distance + (0, 0.69, 0.28)[k] + 0.94 * u * u + 0.17 * sin(5 * u + seed)
    x = direction * u * (distance + 0.2)
    y = (
        height
        + (0, 0.155, -0.125)[k]
        + 0.073 * sin(8 * u + seed)
        + 0.054 * cos(4 * u + center)
    )
    if direction < 0:
        y -= 0.21 * exp(-(((t - 20.4) / 1.46) ** 2))
    x += 0.09 * max(0, t - 28) ** 2
    return np.array([x, y, z])


def flock(t):
    parts, pigments = [], []
    crossing = PASSES[0 if t < 10 else 1 if t < 22.25 else 2]
    for k in range(3):
        p = flight(t, k, crossing)
        if abs(p[0]) > 0.53 * p[2] + 0.38:
            continue
        beat = np.interp(t + CUE, BASS, np.arange(len(BASS))) - 0.047 * k
        effort = np.clip(0.5 + 1.25 * sin(pi * beat), 0, 1)
        phase = 6 * pi * beat
        mesh, color = bird(phase, effort)
        forward = unit(flight(t + 0.02, k, crossing) - flight(t - 0.02, k, crossing))
        span = unit(np.cross(forward, [0, 1, 0]))
        down = np.cross(span, forward)
        bank = 0.58 * sin(1.81 * t + 2 * k) + 0.36 * crossing[1]
        axes = [
            forward,
            down * cos(bank) + span * sin(bank),
            span * cos(bank) - down * sin(bank),
        ]
        p[1] += 0.003 * effort * cos(phase)
        world = p + 0.074 * (mesh @ axes)
        a, b, c = world.transpose(1, 0, 2)
        normal = np.cross(b - a, c - a)
        normal /= np.maximum(1e-10, np.linalg.norm(normal, axis=1, keepdims=True))
        light = abs(normal @ [0.35, -0.86, 0.36])
        color = color * (0.71 + 0.28 * light[:, None])
        haze = np.clip(0.085 * (p[2] - 1.2), 0.016, 0.23)
        sky = np.array([91, 93, 153]) + np.clip((t - 2) / 4, 0, 1) * np.array(
            [122, 110, 34]
        )
        pigments.append(color * (1 - haze) + sky * haze)
        parts.append(world)
    if parts:
        vertices = np.concatenate(parts).reshape(-1, 3).astype("f")
        faces = np.arange(len(vertices), dtype="i").reshape(-1, 3)
        return vertices, faces, np.concatenate(pigments).astype("uint8")
