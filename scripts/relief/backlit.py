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
"""58's counterturns in 50's plumage, lit by the painting and its depth."""

import counterturn
import cv2
import numpy as np
from counterturn import PITCH, ROLL, YAW, film, trio, unit

TEAL = np.array([20, 126, 104])  # 50's vane pigment under its iridescence.
# 58 somersaults and spins flat, which sends a bird tail-first for 19% of its
# turns. Roll about the beak instead, tilted 14 degrees towards 58's axis so
# each landscape keeps its own turn. 58 itself is unchanged.
TILTS = [0 * YAW, PITCH, PITCH, YAW, YAW, 0 * YAW, 0.72 * (YAW + PITCH)]
counterturn.TURNS = [
    (note, unit(ROLL + 0.25 * TILTS[min(j, 6)]))
    for j, (note, _) in enumerate(counterturn.TURNS)
]
counterturn.SENSE = {
    (j, k): counterturn.against(axis, note, k)
    for j, (note, axis) in enumerate(counterturn.TURNS)
    for k in range(3)
}
U, V = np.meshgrid(np.arange(-496, 512, 32), np.arange(-304, 320, 32))


def tone(light):
    return np.maximum(light, 0) ** (1 / 2.2)


class Backlit:
    sun = tint = np.zeros(3)  # 50 has no rim light.

    def __init__(self, t, view, image, depth):
        camera = view.get()
        self.eye, self.axes, self.focal = (
            camera[:3],
            camera[3:12].reshape(3, 3),
            camera[12],
        )
        # Each 32-pixel cell of the painting is a lamp at its place on the
        # landscape, so the moon, the lit grass and the lake sit where they
        # are drawn. Its footprint grows with the square of its distance.
        self.field = cv2.resize(image, (32, 20), interpolation=cv2.INTER_AREA) / 255
        reach = 1 / cv2.resize(depth.get(), (32, 20), interpolation=cv2.INTER_AREA)
        rays = np.stack([U / self.focal, V / self.focal, np.ones(U.shape)], axis=2)
        self.lamps = (rays * reach[:, :, None]).reshape(-1, 3) @ self.axes + self.eye
        # Paint clips its highlights. Restore them so the moonlit sky, the sun
        # behind the rainbow and the lake outshine the rest of their scenes.
        cells = self.field.reshape(-1, 3)
        self.power = cells**2.2 * (1 + 8 * cells.mean(axis=1, keepdims=True) ** 6)
        self.area = reach.reshape(-1, 1) ** 2

    def behind(self, here):
        x, y, z = self.axes @ (here - self.eye)
        at = (16 + self.focal * x / z / 32 - 0.5, 10 + self.focal * y / z / 32 - 0.5)
        at = tuple(np.clip(at, 0, (31, 19)).astype("f"))
        return cv2.getRectSubPix(self.field.astype("f"), (1, 1), at)[0, 0]

    def shade(self, here, world, pigment, thin):
        a, b, c = world.transpose(1, 0, 2)
        n = np.cross(b - a, c - a)
        n /= np.maximum(1e-10, np.linalg.norm(n, axis=1, keepdims=True))
        n *= np.sign(np.sum(n * (self.eye - world.mean(axis=1)), axis=1, keepdims=True))
        thin = np.array(thin)[:, None]
        dark = pigment[:, :1] < 55
        vane = dark & (pigment[:, 1:2] > 30)
        pigment = np.where(vane, TEAL * pigment[:, 1:2] / 60, pigment)

        to = self.lamps - here
        far = np.maximum(0.05, np.sum(to * to, axis=1, keepdims=True))
        # Weigh each lamp by the solid angle it fills as the bird sees it.
        angle = self.area / far
        power = self.power * angle / angle.sum()
        cosine = n @ (to / np.sqrt(far)).T
        # The unseen half of the world behind the camera has the mean colour.
        around = tone(power.sum(axis=0))
        front = tone(np.maximum(0, cosine) @ power)
        back = tone(np.maximum(0, -cosine) @ power)
        color = pigment * (0.3 + 0.45 * around.clip(0, 1) + 0.5 * front)

        # Light from behind comes through the thin outer vanes. They glow
        # like 50's and keep most of their coverage.
        x = np.clip((back.mean(axis=1, keepdims=True) - 0.45) / 0.4, 0, 1)
        lit = x * x * (3 - 2 * x)
        glow = (thin * lit * 2.4).clip(0, 0.9)
        through = 255 * back * np.where(dark, [1.3, 1.02, 0.5], [1.2, 1.12, 0.9])
        color += glow * (through.clip(0, 255) - color)

        haze = np.clip(0.085 * (here[2] - 1.2), 0.016, 0.23)
        color = color * (1 - haze) + 255 * self.behind(here) * haze
        return np.column_stack((color, 255 * thin * (0.05 + 0.2 * lit)))

    def __call__(self, t):
        birds = list(trio(t))
        vertices = np.concatenate([b[1] for b in birds]).reshape(-1, 3).astype("f")
        faces = np.arange(len(vertices), dtype="i").reshape(-1, 3)
        colors = np.concatenate([self.shade(*b) for b in birds])
        return vertices, faces, colors.clip(0, 255).astype("uint8")


if __name__ == "__main__":
    film("backlit", Backlit)
