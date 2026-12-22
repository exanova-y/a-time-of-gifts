"""Articulated magpies projected onto the Petronell sky. Colours are BGR."""

from math import cos, pi, sin

import cv2
import numpy as np

INK = np.array([35, 26, 23])
BLUE = np.array([116, 75, 24])
TEAL = np.array([121, 121, 32])
WHITE = np.array([221, 238, 246])
FIRE = np.array([44, 183, 255])
COLD = np.array([209, 178, 56])
RIM = np.array([138, 233, 255])


class Bird:
    def __init__(self, image, pos, velocity, size, phase, bank, glide, shine):
        self.image = image
        self.p = np.array(pos)
        self.size = size
        self.phase = phase
        self.beat = (1 - glide) * sin(phase)
        self.shine = shine
        self.fog = np.clip(0.47 - size * 0.012, 0, 0.41)
        a = np.arctan2(velocity[1], velocity[0])
        x, y = cos(a), sin(a)
        self.heading = np.array([x, y])
        self.down = np.array([-y, x]) * (1 if x >= 0 else -1)
        self.bank = bank
        self.glide = glide

    def paint(self, points, color):
        poly = self.p + np.array(points) @ self.basis
        color = color * (1 - self.fog) + self.fog * np.array([176, 208, 221])
        cv2.fillPoly(self.image, [np.int32(poly * 16)], tuple(color), cv2.LINE_AA, 4)

    def body(self):
        self.paint(
            [
                (-0.52, 0.02),
                (-0.25, -0.113),
                (0.2, -0.115),
                (0.31, -0.07),
                (0.25, 0.078),
                (0.10, 0.143),
                (-0.12, 0.128),
                (-0.38, 0.055),
            ],
            INK,
        )
        self.paint(
            [
                (-0.37, 0.038),
                (-0.18, -0.018),
                (0.035, 0.065),
                (0.07, 0.14),
                (-0.09, 0.14),
                (-0.26, 0.09),
            ],
            WHITE * 0.88,
        )
        self.head()

    def head(self):
        a = np.arange(16) * pi / 8
        self.paint(np.c_[0.316 + 0.148 * np.cos(a), -0.069 + 0.123 * np.sin(a)], INK)
        self.paint(
            [
                (0.41, -0.102),
                (0.535, -0.07),
                (0.6, -0.035),
                (0.45, -0.019),
                (0.406, -0.036),
            ],
            INK,
        )
        if self.size > 55:
            self.paint(
                [(0.20, -0.16), (0.31, -0.198), (0.379, -0.185), (0.31, -0.18)],
                RIM * 0.85,
            )
            self.paint(
                np.c_[0.38 + 0.012 * np.cos(a), -0.095 + 0.012 * np.sin(a)], WHITE * 0.8
            )

    def tail(self):
        spread = 0.09 + 0.13 * abs(sin(self.bank))
        for j in (-2, 2, -1, 1, 0):
            x = -1.31 + abs(j) ** 1.6 * 0.109
            y = 0.035 + spread * j * 0.59 + 0.041 * self.beat
            color = INK + (TEAL - INK) * (0.23 + 0.15 * cos(j + 1) + 0.4 * self.shine)
            self.paint(
                [
                    (-0.24, 0.02),
                    (x + 0.09, y - 0.063),
                    (x, y - 0.042),
                    (x - 0.02, y + 0.018),
                    (x + 0.07, y + 0.049),
                    (-0.28, 0.058),
                ],
                color,
            )
            self.paint([(-0.28, 0.02), (x, y), (x + 0.14, y + 0.017)], INK)

    def joint(self, side):
        # Dihedral and elbow flex lag the shoulder on the recovery stroke.
        flex = (1 - self.glide) * max(0, cos(self.phase))
        a = 0.24 + 0.83 * self.beat
        b = a - 0.32 * (1 - self.glide) * cos(self.phase) - 0.4 * flex
        roll = side * self.bank
        wrist = np.array([0.16 - 0.13 * flex, -0.42 * sin(a + roll)])
        span = np.array([0.21 - 0.23 * flex, -0.62 * sin(b + roll)])
        return wrist, span

    def wing(self, side):
        wrist, span = self.joint(side)
        lit = self.shine * min(1, abs(span[1]) * 2.2)
        tip = wrist + span
        self.paint(
            [(0.19, 0), wrist, tip * 0.86, (wrist[0] - 0.41, wrist[1]), (-0.34, 0.02)],
            INK,
        )
        if self.size > 16:
            self.primaries(wrist, span, lit)
        else:
            self.paint([wrist, tip, tip + [-0.24, 0.07], wrist + [-0.48, 0.02]], INK)
            self.paint(
                [wrist, wrist + span * 0.85, wrist + span * 0.61 + [-0.24, 0]],
                WHITE * 0.86,
            )
        self.paint(
            [
                (0.15, 0),
                wrist,
                wrist + 0.24 * span + [-0.1, 0],
                wrist + [-0.44, 0],
                (-0.27, 0),
            ],
            INK,
        )
        self.paint(
            [(0.12, 0), wrist + [-0.015, 0], wrist + [-0.17, 0.008], (-0.21, 0)],
            WHITE * 0.94,
        )
        self.paint(
            [(-0.08, 0), wrist + [-0.2, 0], wrist + [-0.36, 0], (-0.29, 0)],
            BLUE * (0.63 + lit * 0.31),
        )

    def primaries(self, wrist, span, lit):
        n = 14 if self.size > 47 else 8
        for j in range(n - 1, -1, -1):
            u = j / (n - 1)
            f = 1.01 - 0.79 * u**1.84 - 0.13 * max(0, 1 - 6 * u)
            root = wrist + [-0.36 * u, 0]
            end = wrist + span * f + [-0.58 * u, 0]
            w = np.array([0.43 / n, 0.25 * u * span[1] / n])
            v = end - root
            self.paint(
                [root + w, end + w * 0.71, end + 0.04 * v, end - w, root - w], INK
            )
            pigment = (WHITE if u < 0.68 else BLUE) * (0.88 if u < 0.68 else 0.63)
            color = pigment * (1 - lit) + lit * (FIRE if u < 0.42 else COLD)
            self.paint(
                [
                    root + 0.18 * v + w * 0.8,
                    end + w * 0.46,
                    end - 0.04 * v - w * 0.75,
                    root + 0.15 * v - w,
                ],
                color,
            )
            if lit > 0.22 and self.size > 46:
                self.paint(
                    [root + 0.57 * v + w * 0.5, end + w * 0.37, end - w * 0.48],
                    RIM * lit + color * (1 - lit),
                )

    def draw(self):
        self.basis = np.stack([self.heading, self.down]) * self.size
        self.tail()
        self.wing(-1)
        self.body()
        self.wing(1)


class Plumage(Bird):
    """Overlapping vanes, white inner webs and translucent tips for study 37."""

    def feather(self, root, tip, width, tone, shine=0):
        v = tip - root
        w = width * np.array([-v[1], v[0]]) / max(0.025, np.linalg.norm(v))
        a = root + 0.38 * v
        b = root + 0.78 * v
        self.paint(
            [
                root,
                a + w,
                b + w * 0.83,
                tip + w * 0.36,
                tip + 0.014 * v,
                tip - w * 0.36,
                b - w * 0.92,
                a - w,
            ],
            tone,
        )
        if self.size < 48:
            return
        self.paint(
            [root, a + w * 0.3, b + w * 0.45, tip, b - w * 0.43, a - w * 0.42],
            tone * 0.78,
        )
        if shine:
            self.paint(
                [a, b + w * 0.65, tip, tip - 0.08 * v - w * 0.46, b - w * 0.55],
                tone * (1 - shine) + RIM * shine,
            )
        self.paint([root, b, tip, b - w * 0.12], INK * 0.8)

    def tail(self):
        axis = 0.056 + 0.025 * sin(self.phase - 0.5)
        for j in [-3, 3, -2, 2, -1, 1, 0]:
            tip = np.array([-1.34 + 0.038 * j * j, axis * j + 0.018])
            pigment = 0.49 + 0.27 * sin(j + 2 * self.bank)
            self.feather(
                np.array([-0.27, 0.03 * j]), tip, 0.067, INK + (TEAL - INK) * pigment
            )

    def wing(self, side):
        wrist, span = self.joint(side)
        lit = self.shine * min(1, abs(span[1]) * 1.86)
        contour = [
            (0.17, 0),
            wrist,
            wrist + 0.43 * span + [-0.16, 0],
            wrist + [-0.37, 0],
            (-0.32, 0.01),
        ]
        self.paint(contour, INK)
        n = 16 if self.size > 55 else 8
        for j in range(n - 1, -1, -1):
            u = j / (n - 1)
            root = wrist * (1 - 0.84 * u * u) + [-0.18 * u, 0]
            length = 1.12 - 0.72 * u**1.4 - 0.19 * max(0, 1 - u * 4)
            tip = root + span * length + [-0.05 - 0.54 * sin(1.83 * u), 0]
            pigment = self.vane(u, lit, j)
            self.feather(root, tip, 0.86 / n, pigment, lit * 0.73)
            self.feather(
                root,
                root + (tip - root) * (0.32 + 0.32 * u),
                0.68 / n,
                INK + (BLUE - INK) * (0.43 + 0.27 * sin(9 * u)),
            )
        self.shoulder(wrist)

    def shoulder(self, wrist):
        self.paint([(0.12, 0), wrist, wrist + [-0.17, 0], (-0.29, 0.02)], INK)
        self.paint(
            [
                (0.1, 0),
                0.72 * wrist,
                0.84 * wrist + [-0.07, 0],
                0.7 * wrist + [-0.15, 0],
                (-0.2, 0.02),
            ],
            WHITE * 0.85,
        )

    def vane(self, u, lit, j):
        # A rim passes across the feather fan as the shoulder banks.
        p = sin(self.phase * 0.6 + u * 5.4)
        base = WHITE * 0.87 if u < 0.61 else BLUE * 0.73
        tint = FIRE * (0.5 + 0.5 * p) + TEAL * (0.5 - 0.5 * p)
        return (base * (1 - lit) + tint * lit) * (0.91 + 0.09 * cos(j))

    def draw(self):
        if self.size < 44:
            return super().draw()
        normal = np.array([-self.heading[1], self.heading[0]])
        self.basis = np.stack([self.heading, normal]) * self.size
        self.tail()
        self.wing(-1)
        self.wing(1)
        self.body()
