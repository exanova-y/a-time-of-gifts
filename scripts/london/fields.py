# /// script
# requires-python = ">=3.13,<3.14"
# dependencies = [
#     "av>=19.1.0",
#     "cupy-cuda13x==14.3.0",
#     "easydict>=1.15",
#     "einops>=0.8.2",
#     "imageio-ffmpeg>=0.8.2",
#     "numba>=0.68.1",
#     "numpy>=2.5.5",
#     "opencv-python-headless>=5.1.0.95",
#     "torch==2.12.0",
#     "torchvision==0.27.0",
#     "tqdm>=4.70.2",
# ]
#
# [tool.uv.sources]
# torch = { index = "cu130" }
# torchvision = { index = "cu130" }
#
# [[tool.uv.index]]
# name = "cu130"
# url = "https://download.pytorch.org/whl/cu130"
# explicit = true
# ///
"""Extract motion and light without copying generated pixels into the scene."""

import sys
from pathlib import Path

import av
import cv2
import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from dusk_brush import direction
from gpu.dusk import depth_maps

CACHE = Path(".dusk/london")
Y, X = np.indices((320, 512), np.float32)


def frames(path):
    with av.open(str(path)) as video:
        for f in video.decode(video=0):
            yield cv2.resize(
                f.to_ndarray(format="rgb24"), (512, 320), interpolation=cv2.INTER_AREA
            )


def registered(clip):
    # Track masonry only. A camera drift in the guide must not turn into a current.
    gray = [cv2.cvtColor(im, cv2.COLOR_RGB2GRAY) for im in clip]
    mask = np.uint8((Y < 164) & ((X < 139) | (X > 340) | (abs(X - 301) < 21)))
    points = cv2.goodFeaturesToTrack(gray[0], 250, 0.012, 6, mask=mask)
    for i, image in enumerate(gray[1:], 1):
        moved, ok, _ = cv2.calcOpticalFlowPyrLK(gray[0], image, points, None)
        good = ok.ravel().astype(bool)
        if good.sum() < 12:
            continue
        matrix, _ = cv2.estimateAffinePartial2D(
            moved[good], points[good], ransacReprojThreshold=1.5
        )
        if matrix is not None and 0.9 < matrix[0, 0] < 1.1:
            clip[i] = cv2.warpAffine(
                clip[i], matrix, (512, 320), borderMode=cv2.BORDER_REFLECT
            )
    return clip


def motion(engine, a, b):
    # Downweight flow at disocclusions and crossing flakes.
    forward = engine.calc(a, b, None)
    reverse = engine.calc(b, a, None)
    match = cv2.remap(
        reverse, X + forward[:, :, 0], Y + forward[:, :, 1], cv2.INTER_LINEAR
    )
    error = np.sum((forward + match) ** 2, axis=2, keepdims=True)
    velocity = (forward - match) * (0.5 / (1 + error))
    return cv2.GaussianBlur(velocity, (0, 0), 1.6).clip(-3, 3)


def surface(clip):
    source = cv2.imread("originals/dusk-london.png")
    height, width = source.shape[:2]
    left = (width - round(1.6 * height)) // 2
    plate = cv2.resize(
        source[:, left : width - left], (1024, 640), interpolation=cv2.INTER_CUBIC
    )
    plate.tofile(CACHE / "plate")
    gray = cv2.cvtColor(plate, cv2.COLOR_BGR2GRAY)
    angle, strength = direction(gray)
    # Separate stable pigment ridges from the low frequencies of the exposure.
    relief = (np.float32(gray) - cv2.GaussianBlur(np.float32(gray), (0, 0), 2.4)) / 255
    depth = np.median(depth_maps(zip(clip)), axis=0).astype(np.float32) / 255
    near = cv2.resize(cv2.GaussianBlur(depth, (0, 0), 2.3), (1024, 640))
    cv2.imwrite(str(CACHE / "depth.jpg"), np.uint8(near * 255))
    np.stack((near, angle, strength, relief), axis=2).astype("f4").tofile(
        CACHE / "surface"
    )


def light_curve():
    # A bank of mist in take 24 provides the timing of the sky clearing over Westminster.
    crop = [
        np.mean(f[180:265, 5:128])
        for f in frames("examples/24-dusk-veo-rainbow-mist.mp4")
    ]
    signal = cv2.GaussianBlur(np.float32(crop)[:, None], (1, 23), 4).ravel()
    return np.interp(
        np.linspace(0, 1, 120),
        np.linspace(0, 1, len(signal)),
        (signal - signal.min()) / max(1.0, np.ptp(signal)),
    )


def illumination(gray):
    small = [cv2.resize(f, (64, 40), interpolation=cv2.INTER_AREA) for f in gray]
    # Smooth in time separately from the fine, fast changes in reflections.
    signal = np.float32(small).reshape(len(gray), -1)
    signal = cv2.GaussianBlur(signal, (1, 17), 3).reshape(-1, 40, 64)
    return [
        cv2.resize(cv2.GaussianBlur(f - signal[0], (0, 0), 1.8), (512, 320))
        for f in signal
    ]


def current(gray):
    high = [np.float32(f) - cv2.GaussianBlur(np.float32(f), (0, 0), 2.4) for f in gray]
    still = np.median(high[:56], axis=0)
    engine = cv2.DISOpticalFlow_create(cv2.DISOPTICAL_FLOW_PRESET_MEDIUM)
    wind = []
    drift = np.zeros((320, 512, 2), np.float32)
    samples = []
    for i in range(120):
        v = motion(engine, gray[max(i - 1, 0)], gray[min(i + 1, 119)])
        wind.append(np.mean(v[32:132, 108:380, 0]))
        drift = 0.81 * drift + v * 0.55
        ripple = 0.5 * high[i] + 0.25 * (high[max(0, i - 1)] + high[min(119, i + 1)])
        samples.append(np.dstack((drift, ripple - still)))
    return samples, wind


def fields(clip):
    gray = [cv2.cvtColor(f, cv2.COLOR_RGB2GRAY) for f in clip]
    samples, wind = current(gray)
    # The gust obscures the far channel after frame 55. Stretch the clear
    # interval there while preserving the faster eddies close to the camera.
    near = np.clip((Y - 242) / 45, 0, 1)[:, :, None]
    with (CACHE / "fields").open("wb") as target:
        for i, change in enumerate(illumination(gray)):
            pos = i * 55 / 119
            j = int(pos)
            far = cv2.addWeighted(samples[j], 1 - (pos - j), samples[j + 1], pos - j, 0)
            water = far + near * (samples[i] - far)
            np.dstack((water, change)).astype("f4").tofile(target)
    gust = cv2.GaussianBlur(np.float32(wind)[:, None], (1, 27), 5).ravel()
    gust -= gust.mean()
    gust /= max(0.04, abs(gust).max())
    np.column_stack((gust, light_curve())).astype("f4").tofile(CACHE / "weather")


if __name__ == "__main__":
    cv2.setNumThreads(5)
    guide = registered(list(frames(CACHE / "reference.mp4")))
    if len(guide) != 120:
        raise ValueError("Export 120 frames from the London workflow")
    surface(guide)
    fields(guide)
