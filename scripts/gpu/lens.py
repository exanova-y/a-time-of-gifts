"""Move two measured flare rings independently of the station and its passengers."""

from pathlib import Path

import cupy as cp
import numpy as np

SOURCE = Path(__file__).with_suffix(".cu").read_text()
sweep = cp.RawKernel(SOURCE, "sweep")


def illuminate(base, image, progress, top=56, plate=None):
    sweep(
        (64, 40),
        (16, 16),
        (
            base,
            image,
            np.float32(progress * 2 * np.pi),
            np.float32(top),
            base if plate is None else plate,
        ),
    )
    return image
