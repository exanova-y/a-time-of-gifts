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
"""Photograph five textured meshes and three flying magpies to the score of 33."""

import argparse
import sys
from pathlib import Path
from time import perf_counter

import cupy as cp
import cv2
import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from duet import Flight
from dusk_dissolve import Separate, playing
from dusk_motion import FPS, X, Y, interpolate, read_clip
from dusk_score import CUE, musical_cut
from dusk_weather import foreground, weather
from gpu.strokes import CUT, ORDER, Strokes, depth_maps, reach
from magpies import flock

CACHE = Path(".dusk/relief")
SIZE = (640, 1024)
CUDA = cp.RawModule(code=Path(__file__).with_name("mesh.cu").read_text())
GRID = (np.prod(SIZE).item() // 256,)
Y0, X0 = np.mgrid[0:641:4, 0:1025:4].astype("f")
RAYS = np.stack(((X0 - 512) / 960, (Y0 - 320) / 960, np.ones_like(X0)), axis=2)
CELLS = np.arange(X0.size).reshape(X0.shape)[:-1, :-1].reshape(-1, 1, 1)
FACES = (CELLS + [[0, 1, 257], [257, 1, 258]]).reshape(-1, 3).astype("i")


def camera(t):
    # Arc across the near ground while tracking a point on the middle slope.
    x = 0.183 * np.sin(0.61 * t - 1.35)
    y = 0.049 * np.cos(0.81 * t)
    z = 0.17 - 0.15 * np.cos(0.78 * t)
    rotation = cv2.Rodrigues(np.array([-y / 4, x / 4, 0.026 * np.sin(0.73 * t)]))[0]
    return cp.asarray([x, y, z, *rotation.ravel(), 1140], dtype="f")


def raster(vertices, faces, view, scale, transmission=None, shutter=0.5):
    hits = cp.zeros(tuple(n * scale for n in SIZE), dtype=cp.uint64)
    args = (
        cp.asarray(vertices),
        cp.asarray(faces),
        np.int32(len(faces)),
        view,
        np.int32(scale),
        hits,
        cp.asarray(transmission) if transmission is not None else np.uint64(0),
        np.float32(shutter),
    )
    CUDA.get_function("raster")(((len(faces) + 127) // 128,), (128,), args)
    return hits


def surface(path, stable):
    maps = depth_maps(zip(read_clip(path)))
    if stable:
        maps = np.median(maps, axis=0, keepdims=True)
    return (
        np.stack(
            [
                cv2.GaussianBlur(cv2.resize(m.astype("f"), (257, 161)), (0, 0), 3.2)
                for m in maps
            ]
        )
        / 255
    )


def mesh(shot, depths):
    scene, path, u = shot
    u = float(u)
    phase = 0.45 + 0.5 * u if scene == "river" else u
    rgb = interpolate(path, phase)
    if scene == "river":
        rgb = foreground(
            scene, weather(scene, rgb, X, Y, phase, sunlight=True), X, Y, u
        )
    maps = depths[path]
    pos = (len(maps) - 1) * phase
    a, b = int(pos), min(int(pos) + 1, len(maps) - 1)
    near = maps[a] + (maps[b] - maps[a]) * np.float32(pos - a)
    return RAYS / (0.055 + 0.48 * near[:, :, None]), rgb


def export(paths, depths):
    uv = np.stack([X0 / 1024, 1 - Y0 / 640], axis=2)
    for scene, name, path in zip(CUT["SCENES"], CUT["SHOT_NAMES"], paths, strict=True):
        vertices, rgb = mesh((scene, path, 0.5), depths)
        if not cv2.imwrite(str(CACHE / f"{name}.png"), rgb[:, :, ::-1]):
            raise OSError(name)
        (CACHE / f"{name}.mtl").write_text(
            f"newmtl paint\nKd 1 1 1\nmap_Kd {name}.png\n"
        )
        with (CACHE / f"{name}.obj").open("w") as obj:
            obj.write(f"mtllib {name}.mtl\no {name}\n")
            # OBJ looks down -Z with +Y up. Wind the faces towards the camera.
            np.savetxt(obj, vertices.reshape(-1, 3) * [1, -1, -1], "v %.7f %.7f %.7f")
            np.savetxt(obj, uv.reshape(-1, 2), "vt %.7f %.7f")
            obj.write("usemtl paint\n")
            np.savetxt(
                obj, np.repeat(FACES[:, ::-1] + 1, 2, axis=1), "f %d/%d %d/%d %d/%d"
            )
        print(CACHE / f"{name}.obj")


def landscape(shot, depths, view):
    vertices, rgb = mesh(shot, depths)
    hits = raster(vertices, FACES, view, 1)
    color, z = cp.empty(rgb.shape, cp.uint8), cp.empty(SIZE, "f")
    CUDA.get_function("textureMesh")(GRID, (256,), (hits, cp.asarray(rgb), color, z))
    depth = z.get()
    if not depth.all():
        raise ValueError(f"{shot}: {(depth == 0).sum()} uncovered pixels")
    return color.get(), ((depth - 0.055) / 0.48).clip(0, 1) * 255, z


def expose(t, view, image, z0, z1, progress, order, duet):
    depth = z0 + (z1 - z0) * max(0, progress)
    formation = duet(t, view, image, depth) if duet else flock
    birds = formation(t)
    if birds is None:
        return image
    share = cp.zeros(SIZE, "f")
    if progress >= 0:
        share = cp.asarray(
            np.clip((reach(progress) - ORDER * order) / 0.38, 0, 1) ** 1.6, dtype="f"
        )
    layer = cp.empty((*SIZE, 4), "f")
    exposure = cp.zeros_like(layer)
    for dt, weight, shutter in [
        (-0.16, 0.25, 0.125),
        (0, 0.5, 0.5),
        (0.16, 0.25, 0.875),
    ]:
        vertices, faces, colors = (formation(t + dt / FPS) if dt else birds) or birds
        transmission = colors[:, 3].copy() if colors.shape[1] == 4 else None
        hits = raster(vertices, faces, view, 2, transmission, shutter)
        colors = np.ascontiguousarray(colors[:, :3])
        CUDA.get_function("plumage")(
            GRID, (256,), (hits, cp.asarray(colors), z0, z1, share, layer)
        )
        exposure += weight * layer
    if duet:
        light = cp.asarray([*formation.sun, *formation.tint], dtype="f")
        CUDA.get_function("rim")(GRID, (256,), (exposure, light, layer))
        exposure = layer
    ink = cv2.GaussianBlur(exposure.get(), (5, 5), 0.59)
    return (image * (1 - ink[:, :, 3:]) + ink[:, :, :3]).clip(0, 255).astype("uint8")


def frames(paths, depths, start, duet=None, sky=None):
    painter = Strokes(True)
    print(f"Depth and setup {perf_counter() - start:.2f}s", flush=True)

    def shot(scene, path, t):
        return scene, path, np.clip(playing(scene, t), 0, 1)

    cut = musical_cut(paths, "veo", camera=shot, dissolve=Separate().reveal)
    for i, frame in enumerate(cut):
        if len(frame) == 3:
            ref, wash, fine = frame
            frame = ref, ref, wash, fine, -1, None, None
        first, second, wash, fine, p, order, index = frame
        t = i / FPS
        view = camera(t)
        a = landscape(first, depths, view)
        b = a if p < 0 else landscape(second, depths, view)
        pair = a[0], b[0], wash, fine, p, order, index
        image = painter.render(i, pair, a[1], b[1])
        if sky is not None and first[0] == "meadow":
            image = sky.paint_sky(image, i, pair, a[1], b[1])
        yield expose(t, view, image, a[2], b[2], p, order, duet)
        if i % 96 == 0:
            print(f"Frame {i} at {perf_counter() - start:.2f}s", flush=True)


def sources():
    CACHE.mkdir(parents=True, exist_ok=True)
    paths = CUT["sources"](Path(".dusk/output/scenes"), cut="veo")
    paths[2] = Path("examples/27-dusk-rainbow-oil.mp4")
    depths = {p: surface(p, i in (2, 4)) for i, p in enumerate(paths)}
    return paths, depths


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    mode = parser.add_mutually_exclusive_group()
    mode.add_argument(
        "--duet",
        action="store_true",
        help="Light the flock and follow each trio with a circling pair",
    )
    mode.add_argument(
        "--meshes", action="store_true", help="Export five textured OBJ snapshots"
    )
    args = parser.parse_args()
    start = perf_counter()
    paths, depths = sources()
    if args.meshes:
        export(paths, depths)
        sys.exit()
    study = "duet" if args.duet else "relief"
    silent = CACHE / f"{study}-silent.mp4"
    CUT["encode"](
        frames(paths, depths, start, Flight if args.duet else None), silent, crf=17
    )
    output = CUT["video_path"](CUT["EXAMPLES"], f"dusk-{study}.mp4")
    CUT["soundtrack"](silent, output, CUE)
    print(f"{output} in {perf_counter() - start:.2f}s")
