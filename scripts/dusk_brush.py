"""Rasterize curved strokes with split bristles and a ridge of lighter pigment."""

import math

import numpy as np
from numba import njit


@njit(cache=True)
def dab(paper, mark, paint, hairs):
    x, y, angle, length, width, curve, pressure, reach = mark
    dx, dy = math.cos(angle), math.sin(angle)
    rx = abs(dx) * length + abs(dy) * width * 1.6
    ry = abs(dy) * length + abs(dx) * width * 1.6
    for row in range(max(0, int(y - ry)), min(paper.shape[0], int(y + ry + 1))):
        for col in range(max(0, int(x - rx)), min(paper.shape[1], int(x + rx + 1))):
            s = ((col - x) * dx + (row - y) * dy) / length
            if abs(s) > 1.12 or s > reach + 0.12:
                continue
            v = ((row - y) * dx - (col - x) * dy) / width + curve * s * s
            if abs(v) >= 1:
                continue
            # Drag the lighter top edge and let individual hairs run past the tip.
            k = (v + 1) * 15
            j = int(k)
            fiber = hairs[j] + (k - j) * (hairs[j + 1] - hairs[j])
            rim = 1 - v * v - 0.84 * s**4 + 0.15 * fiber
            coverage = min(1.0, rim * 4, (reach - s + 0.09 * fiber) * 6)
            if coverage <= 0:
                continue
            alpha = pressure * coverage * min(1.0, 0.9 + 0.14 * fiber)
            glint = 4.5 * fiber - v * 5 + 18 * max(0, 1 - abs(v + 0.68) * 6)
            for c in range(3):
                base = paper[row, col, c]
                paper[row, col, c] = base + alpha * (paint[c] + glint - base)


@njit(cache=True)
def apply(paper, marks, colors, bristles):
    for i in range(len(marks)):
        if marks[i, 6] > 0.01:
            dab(paper, marks[i], colors[i], bristles[i % len(bristles)])


def direction(gray):
    import cv2

    dx = cv2.Sobel(gray, cv2.CV_32F, 1, 0)
    dy = cv2.Sobel(gray, cv2.CV_32F, 0, 1)
    # A structure tensor follows the long axis even across a light/dark reversal.
    tensor = cv2.merge([dy * dy - dx * dx, -2 * dx * dy])
    a, b = cv2.split(cv2.GaussianBlur(tensor, (0, 0), 3.2))
    return 0.5 * np.arctan2(b, a), np.sqrt(cv2.magnitude(a, b))
