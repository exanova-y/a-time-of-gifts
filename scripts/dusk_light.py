"""A glazed blue hour for the reeds and a moving break in the valley clouds."""

from functools import lru_cache

import cv2
import numpy as np
from dusk_brush import direction
from dusk_motion import HEIGHT, WIDTH, X, Y, smooth, texture
from dusk_weather import mist


@lru_cache(maxsize=1)
def bristles():
    rng = np.random.default_rng(153)
    # Bristle groups ride inside broad, gently curving horizontal strokes.
    band = texture(rng, 6, 51) * 4 + texture(rng, 10, 125) * 2.8
    band += texture(rng, 13, 370) * 1.75
    grain = rng.standard_normal(X.shape, dtype=np.float32) * 1.6
    return band, grain


def sky_glaze(rgb, u, height):
    violet = np.float32([64, 65, 101])
    lavender = np.float32([151, 143, 172])
    rose = np.float32([219, 164, 157])
    apricot = np.float32([247, 196, 143])
    h = height[:, :, None]
    sky = violet + (lavender - violet) * smooth(h / 0.65)
    sky += (rose - lavender) * smooth((h - 0.47) / 0.44)
    sky += (apricot - rose) * smooth((h - 0.78) / 0.23)
    red = rgb[:, :, 0]
    # Keep cloud contours from the take, removing the original blue cast.
    broad = cv2.GaussianBlur(red, (0, 0), 11, sigmaY=3)
    cloud = broad - cv2.GaussianBlur(broad, (0, 0), 36)
    tilt = 0.085 * X + 0.015 * np.sin(5 * X + Y * 4)
    lines = cv2.remap(
        bristles()[0],
        WIDTH * (X + 0.1 * u),
        HEIGHT * (Y - tilt + 0.25 * u),
        cv2.INTER_LINEAR,
        borderMode=cv2.BORDER_REFLECT,
    )
    cloud *= 1 - smooth((height - 0.26) / 0.3)
    sky += (lines + cloud * 1.6 - 38 * (X - 0.54) ** 2)[:, :, None]
    moon = smooth((red - 188) / 43)
    halo = cv2.GaussianBlur(moon, (0, 0), 12)
    return sky + (np.float32([255, 245, 212]) - sky) * (moon + 0.44 * halo)[:, :, None]


def stems(gray, silhouette):
    angle, strength = direction(gray)
    # Pull dark pigment along each stem's local tangent, including the curved tips.
    dx, dy = np.cos(angle), np.sin(angle)
    ink = cv2.dilate(silhouette, np.ones((2, 2), np.uint8))
    stroke = np.zeros_like(ink)
    for t in (-8, -4, -2, 0, 2, 4, 8):
        stroke += cv2.remap(
            ink,
            X * WIDTH + t * dx,
            Y * HEIGHT + t * dy,
            cv2.INTER_LINEAR,
            borderMode=cv2.BORDER_REPLICATE,
        )
    return np.maximum(silhouette, stroke / 7 * smooth(strength / 34))


def twilight(frame, u):
    rgb = frame.astype(np.float32)
    gray = cv2.cvtColor(frame, cv2.COLOR_RGB2GRAY)
    horizon = 0.623 + 0.111 * (1 - smooth(u / 0.22))
    sky = sky_glaze(rgb, u, Y / float(horizon))
    blue = rgb[:, :, 2]
    background = cv2.morphologyEx(blue, cv2.MORPH_CLOSE, np.ones((17, 37), np.uint8))
    reed = smooth((background - blue - 7) / 68) * smooth((horizon - Y + 0.06) / 0.12)
    ink = stems(gray, reed)
    visibility = smooth((blue - 65) / 69) * smooth((horizon + 0.042 - Y) / 0.073)
    visibility *= 1 - ink
    value = cv2.GaussianBlur(blue, (0, 0), 11, sigmaY=4)
    shade = np.float32([30, 29, 43])
    ground = shade + (value * 0.22)[:, :, None]
    water = smooth((Y - horizon - 0.016) / 0.10) * smooth((value - 54) / 128)
    ground += water[:, :, None] * np.float32([68, 48, 32])
    ground -= ink[:, :, None] * np.float32([16, 16, 14])
    paint = ground + (sky - ground) * visibility[:, :, None]
    return (paint + bristles()[1][:, :, None]).clip(0, 255).astype(np.uint8)


def valley(frame, u):
    # Follow the cloud bank left, opening the light on the river bend near the end.
    wind = mist(X, Y, u, -0.43)
    center = 1.15 - 1.04 * smooth((u - 0.06) / 1.10)
    offset = X - center + 0.32 * (Y - 0.53) + 0.05 * wind
    beam = np.exp(-((offset / 0.32) ** 2))
    sunlight = beam * smooth((Y + 0.15) / 0.52)
    rgb = frame.astype(np.float32)
    shade = np.float32([0.76, 0.81, 0.94])
    light = rgb * shade + sunlight[:, :, None] * rgb * np.float32([0.42, 0.29, 0.12])
    haze = np.float32([0.23, 0.15, 0.05]) * sunlight[:, :, None]
    return (light + haze * (255 - light)).clip(0, 255).astype(np.uint8)
