# /// script
# requires-python = ">=3.13"
# dependencies = ["numpy", "opencv-python-headless", "imageio-ffmpeg"]
# ///
"""Render Petronell's winter flock against the thin yellow light."""

import subprocess
from math import cos, exp, pi, sin
from pathlib import Path
from time import perf_counter

import cv2
import numpy as np
from dusk_air import Air
from dusk_wings import Bird
from imageio_ffmpeg import get_ffmpeg_exe

FPS = 24
LENGTH = 11.64
CUE = 153.125
OUT = Path("examples/36-dusk-magpies.mp4")


def flock():
    rng = np.random.default_rng(149)
    for direction, start, count in [(1, 0.1, 27), (-1, 4.74, 16)]:
        for j in range(count):
            entry = start + j * 0.092 + rng.normal(0, 0.14)
            rate = rng.uniform(185, 268)
            offset = rng.normal(0, 44)
            scale = rng.uniform(10, 25) if direction == 1 else rng.uniform(14, 36)
            yield direction, entry, rate, offset, scale, rng.uniform(0, 2 * pi)


def sweep(t, b):
    direction, start, rate, offset, _size, seed = b
    d = (t - start) * rate
    x = d if direction > 0 else 1024 - d
    y = 292 + offset - 67 * sin(d * 0.006 + start * 0.32)
    y += np.sign(offset) * 86 * exp(-(((d - 490) / 185) ** 2))
    y += 19 * sin(t * 2 + seed) + 35 * sin(seed + d * 0.005)
    return np.array([x, y])


def circle(t, side):
    u = t - 8.4
    angle = 2.47 * u + side * pi
    x = 539 - 106 * u - 64 * u**3 + 184 * cos(angle)
    y = 266 + 139 * sin(angle) - 15 * u
    return np.array([x, y])


def guest(t, side):
    p = circle(t, side)
    v = (circle(t + 0.035, side) - circle(t - 0.035, side)) / 0.07
    u = t - 8.4
    bank = 0.9 + 0.32 * cos(2 * u + side * pi)
    size = (120 + 26 * cos(u * 2.47 + side * pi)) * exp(-0.105 * u * u)
    phase = 13 * t + side * 1.8 + 0.6 * sin(4 * t)
    glide = 0.87 * exp(-(((u - 0.37 + side * 0.3) / 0.42) ** 2))
    return p, v, size, phase, bank, glide, 0.94 * exp(-0.5 * u * u)


def airborne(t, birds):
    for b in birds:
        p = sweep(t, b)
        if p[0] < -150 or p[0] > 1174:
            continue
        v = (sweep(t + 0.04, b) - sweep(t - 0.04, b)) / 0.08
        seed = b[-1]
        size = b[4] * (1 + 0.15 * sin(t + seed))
        phase = (23 + 0.74 * sin(seed)) * t + seed
        bank = 0.58 * sin(1.5 * t + seed)
        glide = max(0, sin(t * 3.15 + seed)) ** 4 * 0.92
        shine = 0.85 * exp(-(((p[0] - 807) / 155) ** 2))
        yield p, v, size, phase, bank, glide, shine
    for j in range(2):
        pose = guest(t, j)
        if -230 < pose[0][0] < 1254:
            yield pose


def frames():
    cv2.setNumThreads(3)
    sky = cv2.resize(
        cv2.imread("originals/dusk-petronell.png"),
        (1024, 640),
        interpolation=cv2.INTER_AREA,
    )
    birds = list(flock())
    air = Air()
    for i in range(round(FPS * LENGTH)):
        poses = sorted(airborne(i / FPS, birds), key=lambda b: b[2])
        for p, v, size, phase, bank, glide, shine in poses:
            air.inject(*p, *v, size, sin(phase) * (1 - glide))
        air.step()
        image = air.mist(sky)
        for pose in poses:
            Bird(image, *pose).draw()
        yield image


def encode(sequence, output):
    cmd = input_args() + [
        "-t",
        str(LENGTH),
        "-c:v",
        "libx264",
        "-preset",
        "fast",
        "-crf",
        "16",
        "-pix_fmt",
        "yuv420p",
        "-c:a",
        "aac",
        "-b:a",
        "192k",
        "-af",
        "afade=t=in:d=0.1,afade=t=out:st=11:d=0.6",
        "-movflags",
        "+faststart",
        str(output),
    ]
    start = perf_counter()
    with subprocess.Popen(cmd, stdin=subprocess.PIPE) as proc:
        for image in sequence:
            proc.stdin.write(image.tobytes())
        proc.stdin.close()
        if proc.wait():
            raise RuntimeError("Could not encode the flock")
    print(f"{output} rendered in {perf_counter() - start:.2f}s")


def input_args():
    return [
        get_ffmpeg_exe(),
        "-loglevel",
        "error",
        "-y",
        "-f",
        "rawvideo",
        "-pix_fmt",
        "bgr24",
        "-s",
        "1024x640",
        "-r",
        str(FPS),
        "-i",
        "-",
        "-ss",
        str(CUE),
        "-i",
        "src/assets/ambient.mp3",
    ]


if __name__ == "__main__":
    encode(frames(), OUT)
