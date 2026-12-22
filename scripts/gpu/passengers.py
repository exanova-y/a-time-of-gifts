"""Rasterize the commuters and their ground shadows before the CUDA lens pass."""

from pathlib import Path

import cupy as cp
import cv2
import numpy as np
from concourse import clean
from gait import passengers

SOURCE = Path(__file__).with_name("platform.cu").read_text()
raster = cp.RawKernel(SOURCE, "raster")
develop = cp.RawKernel(SOURCE, "develop")
SIDES = 16
angles = np.arange(SIDES) * (2 * np.pi / SIDES)
U, V = np.cos(angles), np.sin(angles)


def mesh(t):
    # Each neighbouring pair of elliptical sections defines a triangle strip.
    sections, strips = [], []
    for transform, parts in passengers(t):
        for tone, rings in parts:
            count = len(sections)
            strips.extend(range(count, count + len(rings) - 1))
            sections.extend((*transform, *ring, tone) for ring in rings)
    x, z, dx, dz, size, side, h, f, width, depth, tone = np.array(sections).T[
        :, :, None
    ]
    lateral = size * (side + width * U)
    forward = size * (f + depth * V)
    vertices = np.empty((len(sections), SIDES, 4), np.float32)
    vertices[:, :, 0] = x + lateral * dz + forward * dx
    vertices[:, :, 1] = size * h
    vertices[:, :, 2] = z - lateral * dx + forward * dz
    vertices[:, :, 3] = tone + 8 * (U * dz + V * dx) + 3 * np.sin(angles * 5)
    return cp.asarray(vertices), cp.asarray(strips, dtype=cp.int32)


class Platform:
    def __init__(self):
        self.photo = cp.asarray(clean(cv2.imread("originals/dusk-station.png")))
        self.plate = cp.empty((640, 1024, 3), cp.uint8)
        self.samples = cp.empty((3, 640, 1024, 3), cp.uint8)
        self.depth = cp.empty((1280, 2048), cp.uint32)
        self.shadow = cp.empty_like(self.depth)

    def draw(self, base, t):
        # A shallow tilt reveals whole strides by the time the pair reach the hall.
        top = np.float32(56 + 190 * np.sin(min(t / 14, 0.5) * np.pi) ** 2)
        for frame, offset in zip(self.samples, (-1, 0, 1), strict=True):
            self.expose(frame, t + offset / 144, top)
        cp.mean(self.samples, axis=0, out=base)
        return top

    def expose(self, base, t, top):
        vertices, strips = mesh(t)
        self.depth.fill(0)
        self.shadow.fill(0)
        raster(
            (len(strips), SIDES, 2),
            (64,),
            (vertices, strips, self.depth, self.shadow, top),
        )
        develop(
            (64, 40),
            (16, 16),
            (self.photo, base, self.plate, self.depth, self.shadow, top),
        )
