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

"""Render cut 29 with dissolves where each stroke carries one scene's colour."""

import argparse
import runpy
from pathlib import Path
from time import perf_counter

import cupy as cp
import cv2
import numpy as np

GPU = runpy.run_path(str(Path(__file__).with_name("dusk.py")), run_name="gpu")
CUT, Canvas, depth_maps = GPU["CUT"], GPU["Canvas"], GPU["depth_maps"]

# Strokes switch over about three seconds of each 3.9 s dissolve (two
# ten-note cycles), with half of them changed on the bass note at its centre.
SPREAD, MIDDLE = 0.9, 0.546
# Weights of the arrival order and of each mark's own key. A small key keeps
# the first marks in patches rather than scattering them like confetti.
ORDER, KEY = 0.74, 0.12


def reach(p):
    return MIDDLE + SPREAD * (p - 0.5)


# Each mark gains a fixed arrival key and the scene it samples. A mark switches
# scene only by respawning, so its colour never averages the two landscapes.
PATCHES = (
    (
        "    m.reach = -1+2.24f*ease(m.age/10);\n",
        (
            "    // Marks ahead of the front arrive as a glaze and thicken as it passes.\n"
            "    if(progress>=0 && m.scene>.5f)\n"
            "        m.pressure *= .3f+.7f*ease((REACH(progress)-ORDER*order[p])/.3f);\n"
            "    m.reach = -1+2.24f*ease(m.age/10);\n"
        ),
    ),
    ("pressure, reach;", "pressure, reach, key, scene;"),
    ("== 20*sizeof", "== 22*sizeof"),
    (
        "    rnd(seed);\n",
        "    unsigned k = seed^0x9e3779b9u; rnd(k); m.key = rnd(k);\n    rnd(seed);\n",
    ),
    (
        "const float2 *flow,\n    const float2 *edges, const float *depth, const unsigned char *src,",
        (
            "const float2 *flow0,\n    const float2 *edges, const float *depth0, const unsigned char *src0,"
            "\n    const float2 *flow1, const float *depth1, const unsigned char *src1,"
            " const float *order, float progress,"
        ),
    ),
    (
        "    Mark &m = marks[i];\n",
        "    Mark &m = marks[i];\n    const float2 *flow = m.scene>.5f ? flow1 : flow0;\n",
    ),
    (
        (
            "    if(!frame || m.age>=life || m.x<0 || m.x>=1024 || m.y<0 || m.y>=640)\n"
            "        start(m,(i+1)*2654435761u+frame*747796405u,size,life,frame);\n"
            "    int p = int(m.y)*1024+int(m.x);\n"
        ),
        (
            "    bool out = m.x<0 || m.x>=1024 || m.y<0 || m.y>=640;\n"
            "    float lag = size>2 ? 0 : .14f;  // Masses arrive before fine accents.\n"
            "    int q = out ? 0 : int(m.y)*1024+int(m.x);\n"
            "    bool flip = progress>=0 && m.scene<.5f && ORDER*order[q]+KEY*m.key+lag < REACH(progress);\n"
            "    if(!frame || m.age>=life || out || flip)\n"
            "        start(m,(i+1)*2654435761u+frame*747796405u,size,life,frame);\n"
            "    int p = int(m.y)*1024+int(m.x);\n"
            "    if(progress<0) m.scene = 0;\n"
            "    else if(flip || (!m.age && ORDER*order[p]+KEY*m.key+lag < REACH(progress))) m.scene = 1;\n"
            "    const float *depth = m.scene>.5f ? depth1 : depth0;\n"
            "    const unsigned char *src = m.scene>.5f ? src1 : src0;\n"
        ),
    ),
    (
        "const float *depth, const unsigned char *base,",
        "const float *depth, const float *depth1, const unsigned char *base,",
    ),
    (
        "    for(int w=0;w<words;w++) {",
        "    for(int pass=0;pass<2;pass++) for(int w=0;w<words;w++) {",
    ),
    (
        "            dab(marks[i],rgb,x,y,depth[p],hair+(i%256)*32);",
        (
            "            if((marks[i].scene>.5f) != pass) continue;  // Incoming paint lies on top.\n"
            "            dab(marks[i],rgb,x,y,(pass ? depth1 : depth)[p],hair+(i%256)*32);"
        ),
    ),
)


def kernel():
    reach = f"#define REACH(p) ({MIDDLE}f+{SPREAD}f*((p)-.5f))\n"
    reach += f"#define ORDER {ORDER}f\n#define KEY {KEY}f\n"
    code = reach + GPU["CUDA"]
    for old, new in PATCHES:
        if code.count(old) != 1:
            raise RuntimeError(f"gpu/dusk.py kernel changed near {old[:40]!r}")
        code = code.replace(old, new)
    return code


class Strokes(Canvas):
    def __init__(self, fine):
        # runpy hands back a copy of the module, so patch the dict Canvas reads.
        scope = Canvas.__init__.__globals__
        scope["CUDA"], original = kernel(), scope["CUDA"]
        try:
            super().__init__(fine, "camera")
        finally:
            scope["CUDA"] = original
        self.marks = cp.zeros((self.n, 22), cp.float32)
        self.before, self.dissolve = None, None

    def prepare(self, image, wash, fine):
        gray = cv2.cvtColor(image, cv2.COLOR_RGB2GRAY)
        boost = 0.15 - 0.4 * fine
        neutral = cv2.cvtColor(gray, cv2.COLOR_GRAY2RGB)
        color = cv2.addWeighted(image, 1 + boost, neutral, -boost, 3)
        pooled = cv2.GaussianBlur(color, (0, 0), 6) if wash else color
        color = cv2.addWeighted(color, 1 - 0.52 * wash, pooled, 0.52 * wash, 0)
        return gray, color, pooled

    def flows(self, gray0, gray1, dissolve):
        # Each landscape keeps its own motion history through a dissolve, so the
        # cut between them never reads as one enormous movement.
        if dissolve != self.dissolve:
            if self.dissolve is not None:
                # The incoming landscape is now the outgoing one. The wave lasts a
                # single beat, so its second dissolve follows the first directly.
                self.marks[:, 21] = 0
                self.previous = self.before
            self.before, self.dissolve = None, dissolve
        flow0 = self.flow(gray0)
        if dissolve is None:
            return flow0, flow0
        self.previous, self.before = self.before, self.previous
        flow1 = self.flow(gray1)
        self.previous, self.before = self.before, self.previous
        return flow0, flow1

    def render(self, index, frame, depth0, depth1):
        from dusk_brush import direction

        image0, image1, wash, fine, p, order, dissolve = frame
        gray0, color0, pooled0 = self.prepare(image0, wash, fine)
        gray1, color1, pooled1 = self.prepare(image1, wash, fine)
        flow0, flow1 = self.flows(gray0, gray1, dissolve)
        # The underpainting trails the strokes that cover it.
        share = np.zeros((640, 1024, 1), np.float32)
        if p >= 0:
            share = np.clip((reach(p) - ORDER * order) / 0.38, 0, 1)[:, :, None] ** 1.6
        color = (color0 * (1 - share) + color1 * share).astype(np.float32)
        pooled = (pooled0 * (1 - share) + pooled1 * share).astype(np.float32)
        gray = cv2.cvtColor(color.astype(np.uint8), cv2.COLOR_RGB2GRAY)
        edges = cp.asarray(np.stack(direction(gray), axis=2))
        base = cp.asarray(
            cv2.GaussianBlur(color, (0, 0), 3 - 2 * fine).astype(np.uint8)
        )
        near0, near1 = (
            cp.asarray(cv2.resize(d, (1024, 640)), dtype=cp.float32) / 255
            for d in (depth0, depth1)
        )
        src0, src1 = cp.asarray(color0), cp.asarray(color1)
        rank = cp.asarray(order if p >= 0 else np.ones((640, 1024)), dtype=cp.float32)
        self.bins.fill(0)
        words = np.int32(self.bins.shape[-1])
        # Same order as the patched advance() signature.
        args = (self.marks, self.bins, flow0, edges, near0, src0)
        args += (flow1, near1, src1, rank, np.float32(p))
        args += (np.int32(self.n), np.int32(index), np.float32(wash))
        args += (np.float32(fine), words)
        self.advance(((self.n + 255) // 256,), (256,), args)
        out = cp.empty_like(base)
        paint = (self.marks, self.bins, self.hair, near0, near1, base, out, words)
        self.paint((64, 40), (16, 16), paint)
        out = out.astype(cp.float32)
        near = near0 * (1 - cp.asarray(share[:, :, 0])) + near1 * cp.asarray(
            share[:, :, 0]
        )
        src = cp.asarray(color)
        detail = cp.maximum(
            (edges[:, :, 1] - 28) / 90, (cp.asarray(gray, cp.float32) - 195) / 40
        )
        detail = detail.clip(0, 1)
        weight = (detail**2 * (3 - 2 * detail) * (0.42 + 0.36 * near))[:, :, None]
        if fine > 0.56:
            weight = cp.maximum(weight, 5.5 * (fine - 0.56))
        paper = out * (1 - weight) + src * weight
        if wash:
            paper = paper * (1 - 0.34 * wash) + cp.asarray(pooled) * (0.34 * wash)
        return cp.asnumpy((paper + self.grain).clip(0, 255).astype(cp.uint8))


def frames():
    from dusk_dissolve import separate

    paths = CUT["sources"](GPU["CACHE"] / "output/scenes", cut="veo")
    return separate(paths, depth_maps)


def main():
    from dusk_score import CUE

    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--out", type=Path, default=CUT["EXAMPLES"])
    parser.add_argument("--start", type=int, default=0, help="first frame to encode")
    parser.add_argument("--count", type=int, help="number of frames to encode")
    args = parser.parse_args()
    start = perf_counter()
    cut = list(frames())
    outgoing = depth_maps([(f[0],) for f in cut])
    incoming = depth_maps([(f[1],) for f in cut])
    canvas = Strokes(any(f[3] for f in cut))
    stop = len(cut) if args.count is None else args.start + args.count
    # Frames before --start still advance the marks so the test matches the full cut.
    rendered = (
        canvas.render(i, f, outgoing[i], incoming[i]) for i, f in enumerate(cut[:stop])
    )
    selected = (image for i, image in enumerate(rendered) if i >= args.start)
    output = CUT["video_path"](args.out, "dusk-gpu-strokes.mp4")
    silent = GPU["CACHE"] / "dusk-gpu-strokes-silent.mp4"
    CUT["encode"](selected, silent, crf=22)
    CUT["soundtrack"](silent, output, CUE + args.start / CUT["FPS"])
    print(f"{output} rendered in {perf_counter() - start:.2f}s")


if __name__ == "__main__":
    main()
