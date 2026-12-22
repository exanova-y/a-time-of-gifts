"""Three crossings, each answered by a pair turning round a shared centre."""

from math import cos, pi, sin

import cv2
import numpy as np
from dusk_score import BASS, CUE
from magpies import PASSES, bird, unit

# Two bass pulses make one flap-and-glide cycle. The last crossing is shorter.
CUES = np.array(BASS)[[0, 8, 12, 20, 24, 28, 32]] - CUE
# Direction in view space and colour of the light on each set.
LIGHTS = np.array(
    [
        [0, 0.23, -0.72, 0.65, 0.53, 0.72, 1],
        [2, 0.23, -0.72, 0.65, 0.53, 0.72, 1],
        [6, -0.64, -0.65, 0.41, 1, 0.88, 0.58],
        [10, -0.64, -0.65, 0.41, 1, 0.88, 0.58],
        [14, 0.51, -0.52, 0.73, 1, 0.72, 0.35],
        [18, 0.51, -0.52, 0.73, 1, 0.72, 0.35],
        [21, -0.39, -0.81, 0.43, 0.52, 0.90, 1],
        [22, -0.39, -0.81, 0.43, 0.52, 0.90, 1],
        [25, 0.64, -0.47, 0.62, 1, 0.78, 0.47],
    ]
)


def trio(u, k, passage):
    _, direction, distance, height, _ = PASSES[passage]
    # Allow the trailing bird's tail to clear the edge on the bass attack.
    v = (u - 0.082 * k) / 0.836
    a = 2 * pi * v + k * 2.3 + passage
    z = distance + (0, 0.56, 0.23)[k] + 0.42 * (v - 0.5) ** 2 + 0.105 * sin(a)
    x = direction * (-0.5 - 0.056 / z + v * (1 + 0.154 / z))
    y = height + (0, 0.16, -0.12)[k] + 0.093 * sin(a) + 0.05 * cos(1.5 * a)
    return np.array([x * z * 1024 / 1140, y, z])


def orbit(u, k, passage):
    q = 2 * u - 1
    direction = PASSES[passage][1]
    angle = 3 * pi * u - 0.53 * sin(2 * pi * u) + k * pi
    # Slow the centre's travel through the middle of the frame. The two
    # birds exchange near and far positions as the orbit tilts towards us.
    drift = 0.115 * q + 0.42 * q**3 + (0.15 if passage == 2 else 0.073) * u**5
    x = direction * (drift + 0.165 * sin(angle))
    y = -0.025 + 0.045 * sin(pi * q) + 0.134 * cos(angle)
    z = (
        (1.34, 1.25, 1.04)[passage]
        + 0.19 * q * q
        + 0.152 * cos(angle)
        + 0.09 * sin(angle)
    )
    return np.array([x * z * 1024 / 1140, y * z * 1024 / 1140, z])


def shade(mesh, pigment, sun, tint, bounce, transmission, daylight):
    a, b, c = mesh.transpose(1, 0, 2)
    n = np.cross(b - a, c - a)
    n /= np.maximum(1e-10, np.linalg.norm(n, axis=1, keepdims=True))
    eye = -mesh.mean(axis=1)
    eye /= np.linalg.norm(eye, axis=1, keepdims=True)
    facing = np.sum(n * eye, axis=1, keepdims=True)
    n *= np.sign(facing)
    diffuse = np.maximum(0, n @ sun)[:, None]
    grazing = (1 - np.abs(facing)).clip(0, 1) ** 2
    halfway = eye + sun
    halfway /= np.linalg.norm(halfway, axis=1, keepdims=True)
    gloss = np.maximum(0, np.sum(n * halfway, axis=1, keepdims=True)) ** 8
    # The dark vanes catch blue-green light as the wing turns.
    sheen = (pigment[:, 0:1] < 55) * (grazing + 0.6 * gloss)
    color = pigment * (0.55 + 0.28 * bounce + 0.64 * diffuse * tint)
    color += tint * (145 * gloss + 85 * grazing * diffuse + 48 * diffuse)
    color += sheen * [8, 45, 64]
    if transmission is None:
        return color + 22 * bounce
    # At dusk the sky lights the wing from behind. The white shoulder
    # feathers stay visible in silhouette without a coloured outline.
    ambient = pigment * (0.2 + 0.24 * bounce) + 15 * bounce
    reflected = (color + 22 * bounce) * 0.90
    rgb = ambient + daylight * (reflected - ambient)
    backlight = np.maximum(0, -n @ sun)[:, None]
    thin = np.array(transmission)[:, None]
    through = thin * (0.44 + 0.40 * np.abs(facing) + 0.20 * backlight)
    rgb += thin * bounce * (14 + 38 * daylight * backlight)
    return np.column_stack((rgb, 255 * through))


class Flight:
    translucent = False

    def __init__(self, t, view, image, depth):
        self.camera = view.get()
        self.index = int(np.clip(np.searchsorted(CUES, t, side="right") - 1, 0, 5))
        self.start, self.end = CUES[self.index : self.index + 2]
        self.pair = self.index % 2
        light = np.array([np.interp(t, LIGHTS[:, 0], v) for v in LIGHTS.T[1:]])
        self.sun = unit(light[:3])
        self.tint = light[3:]
        self.daylight = 1.0
        if self.translucent:
            x = np.clip((t - 2.3) / 3.1, 0, 1)
            self.daylight = x * x * (3 - 2 * x)
            self.tint = self.tint * (0.06 + 0.48 * self.daylight)
        self.sky = (
            cv2.resize(image, (16, 10), interpolation=cv2.INTER_AREA).astype("f") / 255
        )

    def pose(self, t, k, note):
        u = (t - self.start) / (self.end - self.start)
        route = orbit if self.pair else trio

        def point(v):
            return route(v, k, self.index // 2)

        p = point(u)
        ahead = unit(point(u + 0.003) - point(u - 0.003))
        span = unit(np.cross(ahead, [0, 0, 1] if self.pair else [0, 1, 0]))
        down = np.cross(span, ahead)
        bank = 0.59 + 0.35 * sin(2 * t + 2 * k)
        if self.pair:
            bank = 0.37 * sin(3 * pi * u + pi * k) + 0.26
        axes = [
            ahead,
            down * cos(bank) + span * sin(bank),
            span * cos(bank) - down * sin(bank),
        ]
        return p, axes, 0.0

    def __call__(self, t):
        note = np.interp(t + CUE, BASS, np.arange(len(BASS)))
        parts, colors = [], []
        for k in range(3 - self.pair):
            p, axes, spread = self.pose(t, k, note)
            beat = note - 0.047 * k
            flap = np.clip(0.5 + 1.25 * sin(pi * beat), 0, 1)
            transmission = [] if self.translucent else None
            local, pigment = bird(6 * pi * beat, flap * (1 - spread), transmission)
            mesh = p + 0.074 * (local @ axes)
            sample = tuple((np.array([8, 5]) + p[:2] * 1140 / (64 * p[2])).astype("f"))
            bounce = cv2.getRectSubPix(self.sky, (1, 1), sample)[0, 0]
            colors.append(
                shade(
                    mesh,
                    pigment,
                    self.sun,
                    self.tint,
                    bounce,
                    transmission,
                    self.daylight,
                )
            )
            parts.append(mesh)
        vertices = np.concatenate(parts).reshape(-1, 3)
        world = vertices @ self.camera[3:12].reshape(3, 3) + self.camera[:3]
        faces = np.arange(len(vertices), dtype="i").reshape(-1, 3)
        return (
            world.astype("f"),
            faces,
            np.concatenate(colors).clip(0, 255).astype("uint8"),
        )
