"""Relight the oil ground with the clouds and ripples from the second Veo take."""

import cv2
import numpy as np
from dusk_motion import HEIGHT, WIDTH, X, Y, read_clip, smooth


def diffuse(values, radius):
    small = cv2.resize(values, (256, 160), interpolation=cv2.INTER_AREA)
    blurred = cv2.GaussianBlur(small, (0, 0), radius / 4)
    return cv2.resize(blurred, (WIDTH, HEIGHT), interpolation=cv2.INTER_CUBIC)


def pigment():
    plate = cv2.imread("originals/dusk-deluge.png")
    if plate is None:
        raise FileNotFoundError("originals/dusk-deluge.png")
    rgb = cv2.resize(plate, (WIDTH, HEIGHT), interpolation=cv2.INTER_AREA)
    paint = cv2.cvtColor(rgb, cv2.COLOR_BGR2RGB).astype(np.float32) / 255
    gray = cv2.cvtColor(paint, cv2.COLOR_RGB2GRAY)
    # Estimate shallow ridges from local contrast, independent of the broad washes.
    relief = gray - cv2.GaussianBlur(gray, (0, 0), 2)
    dx = cv2.Sobel(relief, -1, 1, 0, scale=0.95)
    dy = cv2.Sobel(relief, -1, 0, 1, scale=0.95)
    return paint, dx, dy, relief


def sunlight(u, clouds, relief):
    # The opening travels from right to left. Its projection bends at the lake.
    centre = 1.04 - 0.91 * u
    slope = 0.25 + 0.31 * u
    distance = X - centre + slope * (0.34 - abs(Y - 0.82))
    distance += 0.028 * np.sin(12 * Y + 6 * u) + 0.13 * relief
    aperture = np.exp(-((distance / 0.217) ** 2))
    sun = (0.79 * aperture + 0.53 * clouds).clip(0, 1)
    return sun, diffuse(sun, 46)


def illuminate(paint, sun, scatter, glint):
    shadow = np.array([0.50, 0.57, 0.76], np.float32)
    direct = np.array([0.81, 0.63, 0.31], np.float32)
    lit = paint * (shadow + direct * sun[:, :, None])
    veil = np.array([0.92, 0.73, 0.46], np.float32)
    lit += scatter[:, :, None] * veil * (0.19 - 0.12 * paint)
    lit += glint[:, :, None] * np.array([1.0, 0.92, 0.72], np.float32)
    # Roll off highlights gradually so pale paint keeps its surface texture.
    excess = np.maximum(0, lit - 0.78)
    return lit - excess + 0.22 * excess / (0.22 + excess)


def prism():
    # Preserve the thin coloured glazes when the opening crosses the rainbow.
    offset = X - 0.525 - 0.65 * np.maximum(0, 0.48 - Y) ** 1.67
    fade = smooth((0.505 - Y) / 0.055)
    bands = [np.exp(-(((offset - x) / 0.022) ** 2)) for x in (-0.023, 0, 0.027)]
    rgb = np.stack(bands, axis=2)
    return (rgb - rgb.mean(axis=2, keepdims=True)) * fade[:, :, None]


def animate(path):
    paint, dx, dy, relief = pigment()
    spectrum = prism()
    frames = read_clip(path)
    gray = [
        cv2.cvtColor(f, cv2.COLOR_RGB2GRAY).astype(np.float32) / 255 for f in frames
    ]
    baseline = diffuse(gray[0], 16)
    lake = smooth((Y - 0.79) / 0.06)
    horizon = np.exp(-(((Y - 0.755) / 0.104) ** 2))
    for i, value in enumerate(gray):
        u = i / (len(gray) - 1)
        change = diffuse(value, 16) - baseline
        sun, scatter = sunlight(u, change, relief)
        # A moving half-vector brings out different edges of the raised pigment.
        tilt = 0.29 - 0.54 * u
        spec = np.exp(-32 * ((dx - tilt) ** 2 + (dy + 0.23) ** 2))
        glint = sun * spec * smooth(9 * (abs(dx) + abs(dy))) * 0.23
        ripples = value - cv2.GaussianBlur(value, (0, 0), 3)
        glint += lake * (0.4 + 1.5 * sun) * ripples
        oil = illuminate(paint, sun, scatter, glint)
        strength = (0.035 + 0.069 * sun) * (1 - 5 * relief).clip(0.35, 1.4)
        oil += spectrum * strength[:, :, None]
        mist = horizon * (0.8 * change.clip(0, 0.4) + 0.065 * scatter)
        oil += mist[:, :, None] * (np.array([0.9, 0.82, 0.71], np.float32) - oil)
        yield (oil.clip(0, 1) * 255 + 0.5).astype(np.uint8)
