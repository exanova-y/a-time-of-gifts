"""Advect two complementary pigments through a projected velocity field."""

import cv2
import numpy as np


class Air:
    def __init__(self):
        h, w = 160, 256
        y, x = np.indices((h, w), np.float32)
        self.grid = np.stack([x, y], axis=2)
        self.vel = np.zeros_like(self.grid)
        self.dye = np.zeros_like(x)
        ky, kx = np.meshgrid(np.fft.fftfreq(h), np.fft.rfftfreq(w), indexing="ij")
        self.k = np.stack([kx, ky], axis=2).astype(np.float32)
        self.unit = self.k / np.maximum(
            1e-6, np.linalg.norm(self.k, axis=2, keepdims=True)
        )
        self.phase = 0

    def inject(self, x, y, vx, vy, span, beat):
        radius = min(8, max(1.9, span * 0.074))
        ix, iy = round(x / 4), round(y / 4)
        r = int(4 * radius)
        if not (-r < ix < 256 + r and -r < iy < 160 + r):
            return
        area = np.s_[max(iy - r, 0) : iy + r + 1, max(ix - r, 0) : ix + r + 1]
        dx, dy = np.moveaxis((self.grid[area] - np.float32([x, y]) / 4) / radius, 2, 0)
        u = np.exp(-0.65 * (dx * dx + dy * dy))
        sign = 1 if vx > 0 else -1
        self.vel[area][..., 0] += u * (vx * 0.0027 - dy * beat * 0.54)
        self.vel[area][..., 1] += u * (vy * 0.0027 + dx * beat * 0.54)
        self.dye[area] += u * (0.48 * dy * sign + 0.19 * beat)

    def step(self):
        self.phase += 0.036
        xy = self.grid - self.vel
        xy[:, :, 0] -= 0.19 + np.sin(self.grid[:, :, 1] * 0.13 + self.phase) * 0.12
        xy[:, :, 1] -= 0.085 * np.cos(self.grid[:, :, 0] * 0.11 + self.phase)
        self.vel = cv2.remap(self.vel, xy, None, cv2.INTER_LINEAR) * 0.976
        v = np.fft.rfft2(self.vel, axes=(0, 1))
        v -= self.unit * np.sum(v * self.unit, axis=-1, keepdims=True)
        self.vel = np.fft.irfft2(v, axes=(0, 1)).astype(np.float32)
        self.dye = cv2.remap(self.dye, xy, None, cv2.INTER_LINEAR) * 0.953

    def mist(self, base):
        dye = cv2.resize(self.dye, (1024, 640), interpolation=cv2.INTER_CUBIC)
        weight = np.tanh(dye * 0.67)
        return cv2.add(
            base, cv2.merge([weight * 28, weight * 36, weight * 38]), dtype=cv2.CV_8U
        )
