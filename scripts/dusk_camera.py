"""Reframe the five oil shots independently before their piano-timed dissolves."""

from pathlib import Path

import cv2
import numpy as np
from dusk_motion import (
    BEAT,
    HEIGHT,
    OVERLAP,
    WIDTH,
    X,
    Y,
    interpolate,
    read_clip,
    smooth,
)
from dusk_score import musical_cut
from dusk_weather import foreground, weather

FOCAL = 960
CENTER = np.float32([WIDTH / 2, HEIGHT / 2])
PIXELS = np.stack((X * WIDTH, Y * HEIGHT), axis=-1)
LENS = np.array([[FOCAL, 0, CENTER[0]], [0, FOCAL, CENTER[1]], [0, 0, 1]])


def pose(scene, u):
    # Start with room to follow the moon up, then look down the meadow slope.
    s = 2 * float(smooth(u)) - 1
    if scene == "meadow":
        return 1.14, (0.5 * s, -1.65 * s, 0), (0, 0)
    if scene == "grass":
        return 1.105, (0.8 * s, 0.92 * s, 0.6 * s), (0, 0)
    if scene == "rainbow":
        return 1.23, (-3.05 * s, -0.82 * s, 1.55 * s), (-0.023 * s, 0)
    if scene == "surf":
        # Retreat as the lip comes over the lens, banking with the curl.
        return 1.17, (1.35 * s, 0.5 * s, -2.6 * s), (0, 0.33 * (1 - s) / 2)
    return 1.30, (-3.45 * s, -0.42 * s, 3.25 * s), (-0.031 * s, 0)


def coordinates(scene, u, surface):
    zoom, angles, (lateral, advance) = pose(scene, u)
    yaw, pitch, roll = np.radians(angles)
    rotation, _ = cv2.Rodrigues(np.array([-pitch, yaw, roll]))
    lens = LENS.copy()
    lens[0, 0] = lens[1, 1] = FOCAL * zoom
    rays = cv2.perspectiveTransform(PIXELS, LENS @ rotation @ np.linalg.inv(lens))
    if surface is None:
        return rays
    # Inverse-project rays into the original view. Iterate because inverse depth
    # is known at the source pixel and the source coordinate depends on depth.
    shift = np.float32([FOCAL * lateral, 0]) - advance * (rays - CENTER)
    source = rays
    for _ in range(3):
        near = cv2.remap(surface, source, None, cv2.INTER_LINEAR)
        source = rays + shift * near[:, :, None]
    return source


def surface_depth(path, depth_maps):
    # A common low-frequency surface keeps mist and spray from bending the camera.
    depth = np.median(depth_maps(zip(read_clip(path))), axis=0).astype(np.float32)
    near = cv2.GaussianBlur(depth, (0, 0), 19)
    return 0.24 + 0.76 * cv2.resize(near, (WIDTH, HEIGHT)) / 255


def timing(scene, t):
    if scene == "meadow":
        return t / (BEAT + OVERLAP)
    if scene == "surf":
        return (t + OVERLAP) / (BEAT + 2 * OVERLAP)
    if scene == "river":
        return (t + OVERLAP / 2) / (BEAT - 1 + OVERLAP / 2)
    return (t + OVERLAP / 2) / (BEAT + OVERLAP)


def tracking_cut(paths, depth_maps, reverse, painter=None):
    paths[2] = Path("examples/27-dusk-rainbow-oil.mp4")
    surfaces = {p: surface_depth(p, depth_maps) for p in paths[2:]}

    def frame(scene, path, t):
        u = float(np.clip(timing(scene, t), 0, 1))
        phase = 1 - u if reverse and scene == "surf" else u
        if scene == "river":
            phase = 0.45 + 0.5 * u
        image = interpolate(path, phase)
        if scene == "river":
            image = weather(scene, image, X, Y, phase, sunlight=True)
            image = foreground(scene, image, X, Y, u)
        xy = coordinates(scene, u, surfaces.get(path))
        view = cv2.remap(image, xy, None, cv2.INTER_CUBIC)
        if painter:
            return painter.paint(view, scene, path, xy, phase, u)
        return view

    if painter:
        return musical_cut(paths, "veo", camera=frame, dissolve=painter.reveal)
    return musical_cut(paths, "veo", camera=frame)
