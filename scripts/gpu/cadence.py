"""Time each pair of downstrokes and the following glide to the piano."""

from bisect import bisect_right
from math import pi

# Local seconds in the Dusk recording starting at 153.125 s. The first
# and third attacks drift slightly against a constant-tempo grid.
ACCENTS = (
    (0.000, 0.395),
    (1.016, 1.360),
    (1.974, 2.333),
    (2.896, 3.318),
    (3.914, 4.264),
    (4.878, 5.240),
    (5.826, 6.208),
    (6.808, 7.166),
    (7.772, 8.138),
    (8.726, 9.094),
    (9.702, 10.064),
    (10.682, 11.056),
)


# Pulses one and five across alternate figures, measured in the same recording.
HALF_TIME = (
    (0.000, 0.800),
    (1.974, 2.722),
    (3.914, 4.668),
    (5.826, 6.588),
    (7.772, 8.522),
    (9.702, 10.462),
)

# Repeat each compressed pair halfway to the next downbeat. Resetting at
# each measured attack keeps the faster rhythm in step with the performance.
DOUBLE_TIME = tuple(
    (start, start + (third - first) / 2)
    for (first, third), (end, _) in zip(
        ACCENTS, (*ACCENTS[1:], (11.64, None)), strict=True
    )
    for start in (first, (first + end) / 2)
)
SCORES = {0.5: DOUBLE_TIME, 1: ACCENTS, 2: HALF_TIME}


def wingbeat(t, stretch=1):
    """Return the shoulder phase and fraction of full extension into a glide."""
    accents = SCORES[stretch]
    recovery = 0.19 * stretch
    index = max(0, bisect_right(accents, (t + recovery, float("inf"))) - 1)
    first, second = accents[index]
    gap = max(first - t, t - second, 0)
    fade = min(1, max(0, (gap / stretch - 0.085) / 0.105))
    glide = fade * fade * (3 - 2 * fade)
    turns = 2 * (t - first) / (second - first)
    if stretch != 1:
        # Hold phase through the glide so tail spread and vane colour stay continuous.
        if t < first:
            turns = max(-1, (t - first) / recovery)
        elif t > second:
            turns = 2 + min(1, (t - second) / recovery)
        turns += 4 * index
    elif gap >= recovery:
        return 0.0, 1.0
    return pi * (1.5 + turns), glide
