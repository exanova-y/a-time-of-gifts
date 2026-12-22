"""Wind-driven layers of mist, lit through a moving break in the clouds."""

from functools import lru_cache

import cv2
import numpy as np


@lru_cache(maxsize=2)
def clouds(seed):
    rng = np.random.default_rng(seed)
    field = np.zeros((320, 1024), np.float32)
    for k in range(6):
        layer = rng.standard_normal((13 << k, 14 << k), dtype=np.float32)
        field += 0.58**k * cv2.resize(layer, (1024, 320), interpolation=cv2.INTER_CUBIC)
    return field


def mist(x, y, u, speed):
    sx = 512 * (x + 0.5 - speed * (u - 0.5))
    sy = 320 * (y + 0.03 * np.sin(8 * x - 4 * u))
    wind = cv2.remap(clouds(3), sx, sy, cv2.INTER_LINEAR, borderMode=cv2.BORDER_REFLECT)
    curl = cv2.remap(
        clouds(8),
        sx - 80 * speed * u,
        sy + wind * 8 + 25 * u,
        cv2.INTER_LINEAR,
        borderMode=cv2.BORDER_REFLECT,
    )
    return 0.7 * wind + 0.5 * curl


def sunbreak(frame, x, y, u, noise):
    # Slow the moving gap in the clouds as the beam crosses the cottages.
    t = u - 0.5
    center = 0.61 + 1.32 * t + 13 * t**3
    axis = x - center + (y - 0.51) * (0.79 - 0.58 * center)
    distance = axis + 0.013 * noise
    patch = np.exp(-((distance / 0.143) ** 2))
    rays = np.exp(-((axis / 0.11) ** 2)) * (0.83 + 0.17 * np.cos(132 * axis))
    hill = np.exp(-(((y - 0.535 - 0.14 * (x - 0.6)) / 0.135) ** 4))
    misty = np.clip((noise + 0.5) * 0.22, 0, 0.56)
    fog = misty * np.exp(-(((y - 0.48 - noise * 0.044) / 0.21) ** 2))
    veil = np.exp(-(((y - 0.35) / 0.34) ** 2))
    shade = (1 - patch) * (0.18 * veil + 0.44 * hill)
    rgb = frame * (1 - shade[:, :, None] * np.float32([1, 0.86, 0.35]))
    rgb += (np.float32([167, 178, 218]) - rgb) * fog[:, :, None]
    reflection = np.exp(-(((x - center) / 0.16) ** 2 + ((y - 0.85) / 0.05) ** 2))
    glow = 0.48 * hill * patch + (0.23 + fog) * rays * veil + 0.2 * reflection
    # Screen warm pigments into the lit fog, preserving detail on the white roofs.
    rgb += (255 - rgb) * glow[:, :, None] * np.float32([0.91, 0.71, 0.27])
    return np.clip(rgb, 0, 255).astype(np.uint8)


def field_light(scene, frame, x, y, u):
    """Moving cloud shadows pick up the existing colour of the sunlit ground."""
    noise = mist(x, y, u, 0.85)
    rgb = frame.astype(np.float32)
    red, green, blue = cv2.split(rgb)
    if scene == "grass":
        grass = np.clip((y + 0.06 * x - 0.44) * 7, 0, 1)
        gold = np.clip((green - blue + 25) / 85, 0, 1)
        ripple = np.tanh(noise + 0.45 * mist(x * 2, y * 3, u, 1.6))
        light = grass * (0.45 + gold) * ripple
        rgb += light[:, :, None] * np.float32([22, 15, 4])
    else:
        # Let the painted slope define the edge of the light. Keep the roofs clear.
        hill = np.clip((red + green - 2 * blue + 35) / 120, 0, 1)
        hill *= np.clip((y - 0.27) * 8, 0, 1) * np.clip((0.8 - y) * 9, 0, 1)
        hill = cv2.GaussianBlur(hill, (0, 0), 3)
        drift = (x - 0.61) + 0.36 * (y - 0.5) - (u - 0.5) * 1.65
        opening = 0.5 + 0.5 * np.tanh(2.3 - 42 * drift**2 + noise * 0.9)
        shadow = hill * (1 - opening)
        rgb *= 1 - shadow[:, :, None] * np.float32([0.47, 0.39, 0.12])
        rgb += (
            (255 - rgb) * (hill * opening)[:, :, None] * np.float32([0.19, 0.12, 0.02])
        )
        wisps = np.clip(noise * 0.16 + 0.08, 0, 0.35) * (1 - hill)
        rgb += (np.float32([172, 177, 210]) - rgb) * wisps[:, :, None]
    # A little warm reflected light in the blue shadows.
    rgb += (blue - red)[:, :, None] * np.float32([0.13, 0.035, -0.12])
    return np.clip(rgb, 0, 255).astype(np.uint8)


def weather(scene, frame, x, y, u, sunlight=False):
    slope = scene == "rainbow"
    noise = mist(x, y, u, 0.63 if slope else -0.52)
    if slope and sunlight:
        return sunbreak(frame, x, y, u, noise)
    if slope:
        veil = np.exp(-(((y - 0.49 - noise * 0.05) / 0.18) ** 2))
        beam = np.exp(-(((x + 0.42 * (y - 0.48) - 1.44 * u + 0.19) / 0.15) ** 2))
        light = beam * np.exp(-(((y - 0.42) / 0.36) ** 2))
        tint = np.array([180, 186, 224], dtype=np.float32)
        exposure = 0.84 + 0.38 * light
    else:
        veil = 1.20 * np.exp(-(((y - 0.33 - noise * 0.05) / 0.33) ** 2))
        light = np.clip(noise * 0.25, -0.24, 0.28) * veil
        tint = np.array([218, 218, 207], dtype=np.float32)
        exposure = 1.0 + 0.33 * light
    alpha = veil * np.clip((noise + 0.35) * 0.27, 0, 0.64)
    if not slope:
        alpha *= 1 - 0.65 * np.clip(
            (frame[:, :, 0].astype(np.float32) - 192) / 48, 0, 1
        )
    rgb = frame * ((1 - alpha) * exposure)[:, :, None] + alpha[:, :, None] * tint
    rgb += light[:, :, None] * np.array([50, 38, 19], dtype=np.float32)
    return np.clip(rgb, 0, 255).astype(np.uint8)


def foreground(scene, frame, x, y, u):
    """Near fog passes the lens independently of the distant hills."""
    valley = scene == "river"
    size = 0.64 - 0.16 * u
    px = (x - 0.5) * size + 0.4
    py = 0.86 * y - 0.09 * u
    cloud = mist(px, py, u, -0.25 if valley else 0.21)
    cloud = cv2.GaussianBlur(cloud, (0, 0), 3.5)
    bank = 0.8 - 0.12 * np.cos(5 * x + u) + 0.05 * cloud
    depth = np.exp(-(((y - bank) / 0.16) ** 2))
    alpha = depth * np.clip(0.35 + cloud * 0.33, 0, 0.8)
    if valley:
        color = (225, 220, 204)
        alpha *= 0.42 + 0.58 * np.clip(abs(x - 0.4) * 4, 0, 1)
    else:
        color = (192, 190, 230)
        alpha *= 0.58
    fog = np.full_like(frame, color)
    return cv2.blendLinear(frame, fog, 1 - alpha, alpha)
