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

import sys
from pathlib import Path
from time import perf_counter

import cupy as cp
import cv2
import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from gpu.strokes import CUT, ORDER, Strokes, depth_maps, reach
from dusk_dissolve import Separate, playing
from dusk_motion import FPS, X, Y, interpolate, read_clip
from dusk_score import CUE, musical_cut
from dusk_weather import foreground, weather
from magpies import flock

CACHE = Path(".dusk/relief")
SIZE = (640, 1024)
CUDA = cp.RawModule(code=Path(__file__).with_name("mesh.cu").read_text())
GRID = (np.prod(SIZE).item() // 256,)
Y0, X0 = np.mgrid[0:641:4, 0:1025:4].astype("f")
RAYS = np.stack(((X0-512)/960, (Y0-320)/960, np.ones_like(X0)), axis=2)
CELLS = np.arange(X0.size).reshape(X0.shape)[:-1, :-1].reshape(-1, 1, 1)
FACES = (CELLS + [[0, 1, 257], [257, 1, 258]]).reshape(-1, 3).astype("i")


def camera(t):
    # Arc across the near ground while tracking a point on the middle slope.
    x = .183*np.sin(.61*t-1.35)
    y = .049*np.cos(.81*t)
    z = .17-.15*np.cos(.78*t)
    rotation = cv2.Rodrigues(np.array([-y/4, x/4, .026*np.sin(.73*t)]))[0]
    return cp.asarray([x,y,z,*rotation.ravel(),1140], dtype="f")


def raster(vertices, faces, view, scale):
    hits = cp.zeros(tuple(n*scale for n in SIZE), dtype=cp.uint64)
    args = (cp.asarray(vertices), cp.asarray(faces), np.int32(len(faces)), view, np.int32(scale), hits)
    CUDA.get_function("raster")(((len(faces)+127)//128,), (128,), args)
    return hits


def surface(path, stable):
    maps = depth_maps(zip(read_clip(path)))
    if stable:
        maps = np.median(maps, axis=0, keepdims=True)
    return np.stack([cv2.GaussianBlur(cv2.resize(m.astype("f"), (257,161)), (0,0), 3.2) for m in maps])/255


def landscape(shot, depths, view):
    scene, path, u = shot
    u = float(u)
    phase = .45 + .5*u if scene=="river" else u
    rgb = interpolate(path,phase)
    if scene=="river":
        rgb = foreground(scene,weather(scene,rgb,X,Y,phase,sunlight=True),X,Y,u)
    maps = depths[path]
    pos = (len(maps)-1)*phase
    a,b = int(pos),min(int(pos)+1,len(maps)-1)
    near = maps[a]+(maps[b]-maps[a])*np.float32(pos-a)
    vertices = RAYS/(.055+.48*near[:,:,None])
    hits = raster(vertices, FACES, view, 1)
    color, z = cp.empty(rgb.shape,cp.uint8), cp.empty(SIZE,"f")
    CUDA.get_function("textureMesh")(GRID,(256,),(hits,cp.asarray(rgb),color,z))
    depth = z.get()
    if not depth.all():
        raise ValueError(f"{scene} {u:.3f}: {(depth==0).sum()} uncovered pixels")
    return color.get(), ((depth-.055)/.48).clip(0,1)*255, z


def expose(t, view, image, z0, z1, progress, order):
    birds = flock(t)
    if birds is None:
        return image
    vertices, faces, colors = birds
    hits = raster(vertices, faces, view, 2)
    share = cp.zeros(SIZE,"f")
    if progress>=0:
        share = cp.asarray(np.clip((reach(progress)-ORDER*order)/.38,0,1)**1.6, dtype="f")
    layer = cp.empty((*SIZE,4),"f")
    CUDA.get_function("plumage")(GRID,(256,),(hits,cp.asarray(colors),z0,z1,share,layer))
    ink = cv2.GaussianBlur(layer.get(), (5,5), .67)
    return (image*(1-ink[:,:,3:])+ink[:,:,:3]).clip(0,255).astype("uint8")


def frames():
    start = perf_counter()
    paths = CUT["sources"](Path(".dusk/output/scenes"),cut="veo")
    paths[2]=Path("examples/27-dusk-rainbow-oil.mp4")
    depths = {p:surface(p,i in (2,4)) for i,p in enumerate(paths)}
    painter = Strokes(True)
    print(f"Depth and setup {perf_counter()-start:.2f}s",flush=True)

    def shot(scene,path,t):
        return scene,path,np.clip(playing(scene,t),0,1)

    cut = musical_cut(paths,"veo",camera=shot,dissolve=Separate().reveal)
    for i,frame in enumerate(cut):
        if len(frame)==3:
            ref,wash,fine = frame
            frame = ref,ref,wash,fine,-1,None,None
        first,second,wash,fine,p,order,index = frame
        t=i/FPS
        view=camera(t)
        a=landscape(first,depths,view)
        b=a if p<0 else landscape(second,depths,view)
        pair=a[0],b[0],wash,fine,p,order,index
        image=painter.render(i,pair,a[1],b[1])
        yield expose(t,view,image,a[2],b[2],p,order)
        if i%96==0:
            print(f"Frame {i} at {perf_counter()-start:.2f}s",flush=True)


if __name__=="__main__":
    CACHE.mkdir(parents=True,exist_ok=True)
    start=perf_counter()
    silent=CACHE/"silent.mp4"
    CUT["encode"](frames(),silent,crf=17)
    output=CUT["video_path"](CUT["EXAMPLES"],"dusk-relief.mp4")
    CUT["soundtrack"](silent,output,CUE)
    print(f"{output} in {perf_counter()-start:.2f}s")
