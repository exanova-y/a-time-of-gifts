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
"""Estimate the relief of 29's closing valley for the aerial camera."""

import sys
from pathlib import Path

import av
import cv2
import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from gpu.dusk import depth_maps

CACHE = Path(".dusk/aerial")
FIRST = 632  # The last dissolve has cleared by this frame.

if __name__ == "__main__":
    with av.open("examples/29-dusk-gpu-camera.mp4") as video:
        clip = [f.to_ndarray(format="rgb24") for f in video.decode(video=0)][FIRST:]
    # Drifting mist changes the estimate from frame to frame. The ground does not move.
    near = np.median(depth_maps(zip(clip)), axis=0).astype(np.float32) / 255
    near = cv2.resize(near, (1024, 640), interpolation=cv2.INTER_CUBIC)
    cv2.GaussianBlur(near, (0, 0), 5).astype("f4").tofile(CACHE / "near")
    cv2.imwrite(str(CACHE / "near.jpg"), np.uint8(255 * near.clip(0, 1)))
