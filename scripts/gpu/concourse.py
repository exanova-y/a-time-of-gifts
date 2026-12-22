"""Build the empty concourse once, in full-resolution station coordinates."""

import cv2
import numpy as np


def fold(x, start, width):
    """Mirror the sampled strip at its edges to avoid jumps in brightness."""
    return start + np.abs((x - start + width) % (2 * width) - width)


def clean(photo):
    y, x = np.indices(photo.shape[:2], np.float32)
    plate = photo.astype(np.float32)

    def strip(u):
        return cv2.remap(plate, u, y, cv2.INTER_LINEAR)

    def replace(mask, color, radius):
        a = cv2.GaussianBlur(mask.astype(np.float32), (0, 0), radius)[..., None]
        plate[:] += (color - plate) * a

    # Continue the wall between the two passengers, retaining its horizontal seams.
    wall = cv2.remap(plate, fold(x, 411, 45), np.maximum(y, 424), cv2.INTER_LINEAR)
    # Keep the smaller flare from repeating in the reflected strip.
    transom = cv2.remap(
        plate,
        np.minimum(290, x),
        np.minimum(354, 318 + 0.48 * (y - 318)),
        cv2.INTER_LINEAR,
    )
    transom[:, 68:112] = plate[332, 68:112]
    edge = np.clip((438 - y) / 81, 0, 1)[..., None]
    wall += (transom - wall) * edge
    blur = cv2.blur(wall, (75, 1))
    wall += (blur - wall) * np.clip((y - 562) / 40, 0, 0.83)[..., None]
    shade = np.clip((300 - x) * 0.0023, 0, 0.58)
    wall *= 1 - shade[..., None] * np.clip((y - 337) / 44, 0, 1)[..., None]
    wall += np.exp(-(((x - 290) / 120) ** 2) - ((y - 570) / 155) ** 2)[
        ..., None
    ] * np.array([6, 13, 25])
    # Restore the source's broad lens reflection for the travelling halo pass.
    a = 0.879 * (x - 393) + 0.477 * (y - 457)
    b = 0.956 * (0.879 * (y - 457) - 0.477 * (x - 393))
    ring = np.hypot(a, b) - 269
    for i, tint in enumerate([27, 45, 53]):
        wall[..., i] += tint * (
            np.exp(-(((ring - (i - 1) * 6) / 11) ** 2))
            + 0.42 * np.exp(-((ring / 24) ** 2))
        )

    # Preserve the gritty paving texture but project one consistent set of
    # grout lines. The exposed tile lies between the two long shadows.
    dist = np.maximum(y - 447, 230)
    width = dist * 0.23
    left = 346 + 0.013 * dist
    sample = fold(
        x, np.maximum(355, 380 - (y - 715) * 0.18), np.maximum(15, width - 42)
    )
    detail = strip(sample)
    floor = detail - cv2.GaussianBlur(detail, (0, 0), 3)
    mid = cv2.blur(strip(sample), (153, 1))
    shade = np.exp(-(((x - 415) / (dist * 0.37)) ** 2))
    shade = np.clip(shade * 0.92 + np.exp(-(((x - 475) / 135) ** 2)) * 0.25, 0, 1)[
        ..., None
    ]
    floor = (mid + floor) * shade + (1 - shade) * np.array([19, 22, 28])
    line = np.abs((x - left + width * 0.5) % width - width * 0.5)
    floor *= (1 - 0.58 * np.exp(-((line / 1.2) ** 2)) * np.clip((y - 710) / 100, 0, 1))[
        ..., None
    ]
    shaft = np.exp(-(((x - 630 + 0.9 * (y - 540)) / 81) ** 2) - ((y - 640) / 74) ** 2)
    wall += (shaft * np.clip((577 - x) / 52, 0, 1))[..., None] * np.array([17, 31, 44])
    ground = np.clip((y - 690) / 36, 0, 1)[..., None]
    fill = wall + (floor - wall) * ground
    central = (x >= 68) & (x < 421) & (y > 334)
    central &= (y > 378) | (x < 110) | (x > 220)
    central &= (x < 390) | (y > 426)
    central |= (x > 406) & (x < 570) & (y > 429) & (y < 719)
    central |= (x > 99) & (x < 543 + 0.61 * (y - 715)) & (y >= 712)
    replace(central, fill, 4)
    # The sunlit opening between the columns continues behind the distant group.
    opening = strip(654 + (x - 655) * 0.09)
    opening = cv2.GaussianBlur(opening, (0, 0), 2)
    opening *= (1 - np.clip((x - 655) * 0.003, 0, 0.3))[..., None]
    replace((x > 663) & (y > 441) & (y < 615), opening, 5)
    return np.clip(plate, 0, 255).astype(np.uint8)
