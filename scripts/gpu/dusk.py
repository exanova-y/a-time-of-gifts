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

"""Render a piano-timed Dusk cut with video depth and CUDA brushwork."""

import hashlib
import runpy
import sys
from pathlib import Path
from time import perf_counter

import cupy as cp
import cv2
import numpy as np

SCRIPTS = Path(__file__).resolve().parents[1]
CACHE = Path(".dusk")
sys.path[:0] = [str(SCRIPTS), str(CACHE / "Video-Depth-Anything")]
CUT = runpy.run_path(str(SCRIPTS / "dusk-cut.py"))


def infer(images):
    import torch
    from video_depth_anything.video_depth import VideoDepthAnything

    model = VideoDepthAnything("vits", 64, [48, 96, 192, 384])
    weights = CACHE / "video_depth_anything_vits.pth"
    model.load_state_dict(torch.load(weights, map_location="cpu", weights_only=True))
    model.eval().cuda()
    with torch.inference_mode():
        depth, _ = model.infer_video_depth(images, CUT["FPS"], input_size=280)
    if not np.isfinite(depth).all():
        raise ValueError("Nonfinite video depth")
    # Smooth the range across time to keep a single outlier from resizing the brushes.
    low, high = np.percentile(depth[:, ::4, ::4], (2, 98), axis=(1, 2))
    limits = cv2.GaussianBlur(np.stack((low, high)), (25, 1), 5)
    low, high = limits.astype(np.float32)[:, :, None, None]
    near = (depth - low) / np.maximum(high - low, 1e-5)
    return np.rint(255 * near.clip(0, 1)).astype(np.uint8)


def depth_maps(frames):
    images = np.stack(
        [cv2.resize(f, (512, 320), interpolation=cv2.INTER_AREA) for f, *_ in frames]
    )
    key = hashlib.blake2b(images, digest_size=12).hexdigest()
    path = CACHE / f"vda-small-280-{key}.npy"
    if path.exists():
        return np.load(path, mmap_mode="r")
    maps = infer(images)
    np.save(path, maps)
    return maps


def compose(name, folder=Path("examples")):
    from dusk_camera import tracking_cut
    from dusk_glaze import Glaze
    from dusk_oil import animate
    from dusk_score import musical_cut

    if (CUT["WIDTH"], CUT["HEIGHT"]) != (1024, 640):
        raise ValueError("The CUDA tiles require 1024 × 640 frames")
    score = "veo" if name in ("oil", "camera", "reverse", "glaze") else name
    paths = CUT["sources"](CACHE / "output/scenes", cut=score)
    if name == "glaze":
        return tracking_cut(paths, depth_maps, False, Glaze(Canvas, depth_maps))
    if name in ("camera", "reverse"):
        return list(tracking_cut(paths, depth_maps, name == "reverse"))
    if name == "oil":
        study = CUT["video_path"](folder, "dusk-rainbow-oil.mp4")
        CUT["encode"](animate(paths[2]), study, crf=14)
        paths[2] = study
    return list(musical_cut(paths, score, depth_maps))


# Each tile's bit set records coverage without changing the order of translucent marks.
CUDA = r"""
struct Mark {
    float x, y, angle, size, aspect, curve, age, depth;
    float tint[3], color[3], dx, dy, length, width, pressure, reach;
};
static_assert(sizeof(Mark) == 20*sizeof(float), "Canvas.marks stride mismatch");
__device__ float rnd(unsigned &seed) {
    seed ^= seed << 13; seed ^= seed >> 17; seed ^= seed << 5;
    return (seed >> 8) * 0x1p-24f;
}
__device__ float ease(float t) {
    t = __saturatef(t);
    return t*t*(3-2*t);
}
__device__ void start(Mark &m, unsigned seed, float size, int life, int frame) {
    rnd(seed);
    m.x = rnd(seed)*1024; m.y = rnd(seed)*640;
    m.angle = rnd(seed)*6.283185f;
    m.size = size*(.65f+.8f*rnd(seed));
    m.aspect = 1.9f+2.4f*rnd(seed);
    m.curve = rnd(seed)-.5f;
    m.age = frame ? 0 : int(rnd(seed)*life);
    float hue = 2*rnd(seed)-1, tint = 2*rnd(seed)-1, v = 32*rnd(seed)-16;
    m.tint[0] = 17*hue+10*tint+v;
    m.tint[1] = 4*hue-10*tint+v;
    m.tint[2] = -20*hue+9*tint+v;
}
__device__ void bin(const Mark &m, unsigned *bins, int i, int words) {
    float rx = fabsf(m.dx)*m.length*1.12f+fabsf(m.dy)*m.width*1.65f;
    float ry = fabsf(m.dy)*m.length*1.12f+fabsf(m.dx)*m.width*1.65f;
    for (int y=max(0,int(m.y-ry)/16); y<=min(39,int(m.y+ry)/16); ++y)
        for (int x=max(0,int(m.x-rx)/16); x<=min(63,int(m.x+rx)/16); ++x)
            atomicOr(bins+(y*64+x)*words+i/32,1u<<(i%32));
}
extern "C" __global__ void advance(Mark *marks, unsigned *bins, const float2 *flow,
    const float2 *edges, const float *depth, const unsigned char *src,
    int n, int frame, float wash, float fine, int words) {
    int i = blockIdx.x*blockDim.x+threadIdx.x;
    if(i>=n) return;
    Mark &m = marks[i];
    float size = i<1650 ? 10 : i<10550 ? 4.1f : i<24550 ? 1.65f : 1.85f;
    int life = i<1650 ? 52 : i<10550 ? 40 : i<24550 ? 31 : 44;
    float2 f = flow[int(m.y/2)*512+int(m.x/2)];
    m.x += 2*f.x; m.y += 2*f.y; m.age++;
    if(!frame || m.age>=life || m.x<0 || m.x>=1024 || m.y<0 || m.y>=640)
        start(m,(i+1)*2654435761u+frame*747796405u,size,life,frame);
    int p = int(m.y)*1024+int(m.x);
    float weight = __saturatef(edges[p].y/38);
    m.angle += sinf(2*(edges[p].x-m.angle))*.16f*weight;
    // Long horizontal strokes in the sky, steeper marks closer to the viewer.
    float field = FIELD * __saturatef(2*fine);
    float gust = sinf(.016f*m.x+.043f*m.y-.085f*frame);
    float tilt = .16f*gust + ease(1.75f*depth[p])*1.18f;
    m.angle += field*(1-weight)*.11f*sinf(2*(tilt-m.angle));
    sincosf(m.angle,&m.dy,&m.dx);
    float blend = (!frame || !m.age || fabsf(m.depth-depth[p])>.17f) ? 1 : .47f;
    m.depth = depth[p];
    for(int c=0;c<3;c++)
        m.color[c] += blend*(src[3*p+c]+m.tint[c]-m.color[c]);
    float scale = m.size*(.7f+.6f*m.depth)*(i<24550 ? 1-.68f*fine : 1);
    m.length = scale*m.aspect*(1+.78f*wash);
    m.length *= 1+field*(.7f+.32f*gust);
    m.width = scale*(1+.92f*wash);
    m.pressure = ease((life-m.age)/8)*ease(m.age/3)*(size>2 ? .83f : .22f+.64f*weight);
    m.pressure *= (1-(size<2 ? .87f : .76f)*wash)*(.8f+.4f*m.depth);
    if(i>=24550) m.pressure *= fine*__saturatef(.25f+weight);
    m.reach = -1+2.24f*ease(m.age/10);
    if(m.pressure>.01f) bin(m,bins,i,words);
}
__device__ void dab(const Mark &m, float *rgb, int x, int y, float near, const float *h) {
    float s = ((x-m.x)*m.dx+(y-m.y)*m.dy)/m.length;
    if(fabsf(s)>1.12f || s>m.reach+.12f) return;
    float v = ((y-m.y)*m.dx-(x-m.x)*m.dy)/m.width+m.curve*s*s;
    if(fabsf(v)>=1) return;
    float k = (v+1)*15;
    int j = int(k);
    float fiber = h[j]+(k-j)*(h[j+1]-h[j]);
    float rim = 1-v*v-.84f*s*s*s*s+.15f*fiber;
    float coverage = __saturatef(fminf(4*rim,(m.reach-s+.09f*fiber)*6));
    // Taper the bristles at an occlusion to keep sky off the foreground.
    float gate = 1-ease((fabsf(near-m.depth)-.06f)/.19f);
    float alpha = m.pressure*coverage*__saturatef(.9f+.14f*fiber)*gate;
    float glint = 4.5f*fiber-v*5+18*fmaxf(0,1-fabsf(v+.68f)*6);
    for(int c=0;c<3;c++) rgb[c] += alpha*(m.color[c]+glint-rgb[c]);
}
extern "C" __global__ void paint(const Mark *marks, const unsigned *bins, const float *hair,
    const float *depth, const unsigned char *base, unsigned char *out, int words) {
    int x = blockIdx.x*16+threadIdx.x, y = blockIdx.y*16+threadIdx.y;
    int p = y*1024+x;
    float rgb[3];
    for(int c=0;c<3;c++) rgb[c] = base[3*p+c];
    bins += (blockIdx.y*64+blockIdx.x)*words;
    for(int w=0;w<words;w++) {
        for(unsigned bits=bins[w];bits;bits &= bits-1) {
            int i = 32*w+__ffs(bits)-1;
            dab(marks[i],rgb,x,y,depth[p],hair+(i%256)*32);
        }
    }
    for(int c=0;c<3;c++) out[3*p+c] = 255*__saturatef(rgb[c]/255);
}
"""


class Canvas:
    def __init__(self, fine, cut):
        self.oil = cut in ("oil", "camera", "reverse")
        self.walk = cut in ("walk", "veo") or self.oil
        field = cut == "field" or self.walk
        module = cp.RawModule(code=CUDA, options=(f"-DFIELD={int(field)}",))
        self.advance = module.get_function("advance")
        self.paint = module.get_function("paint")
        self.n = 61050 if fine else 24550
        self.marks = cp.zeros((self.n, 20), cp.float32)
        self.bins = cp.empty((40, 64, (self.n + 31) // 32), cp.uint32)
        rng = np.random.default_rng(133)
        self.hair = cp.asarray(rng.standard_normal((256, 32), dtype=np.float32))
        grain = rng.standard_normal((640, 1024, 1), dtype=np.float32)
        self.grain = cp.asarray(grain) * 2.7
        self.motion = cv2.DISOpticalFlow_create(cv2.DISOPTICAL_FLOW_PRESET_FAST)
        self.previous = None

    def flow(self, gray):
        small = cv2.resize(gray, (512, 320), interpolation=cv2.INTER_AREA)
        flow = np.zeros((320, 512, 2), np.float32)
        if self.previous is not None:
            flow = cv2.GaussianBlur(
                self.motion.calc(self.previous, small, None), (0, 0), 2.5
            )
        self.previous = small
        return cp.asarray(flow)

    def rasterize(self, index, flow, edges, near, src, base, wash, fine):
        self.bins.fill(0)
        words = np.int32(self.bins.shape[-1])
        args = (self.marks, self.bins, flow, edges, near, src)
        args += (np.int32(self.n), np.int32(index))
        args += (np.float32(wash), np.float32(fine), words)
        self.advance(((self.n + 255) // 256,), (256,), args)
        out = cp.empty_like(base)
        self.paint(
            (64, 40),
            (16, 16),
            (self.marks, self.bins, self.hair, near, base, out, words),
        )
        return out

    def render(self, index, frame, depth):
        from dusk_brush import direction

        image, wash, fine = frame
        gray = cv2.cvtColor(image, cv2.COLOR_RGB2GRAY)
        edges = cp.asarray(np.stack(direction(gray), axis=2))
        boost = 0.15 - (0.4 * fine if self.walk else 0)
        neutral = cv2.cvtColor(gray, cv2.COLOR_GRAY2RGB)
        color = cv2.addWeighted(image, 1 + boost, neutral, -boost, 3)
        pooled = cv2.GaussianBlur(color, (0, 0), 6) if wash else color
        color = cv2.addWeighted(color, 1 - 0.52 * wash, pooled, 0.52 * wash, 0)
        base = cp.asarray(cv2.GaussianBlur(color, (0, 0), 3 - 2 * fine))
        src = cp.asarray(color)
        near = cp.asarray(cv2.resize(depth, (1024, 640)), dtype=cp.float32) / 255
        out = self.rasterize(index, self.flow(gray), edges, near, src, base, wash, fine)
        detail = cp.maximum(
            (edges[:, :, 1] - 28) / 90, (cp.asarray(gray, dtype=cp.float32) - 195) / 40
        )
        detail = detail.clip(0, 1)
        weight = (detail**2 * (3 - 2 * detail) * (0.42 + 0.36 * near))[:, :, None]
        # Only the rainbow exceeds the meadow's 0.56 detail level in this score.
        if self.oil and fine > 0.56:
            weight = cp.maximum(weight, 5.5 * (fine - 0.56))
        paper = out * (1 - weight) + src * weight
        if wash:
            paper = paper * (1 - 0.34 * wash) + cp.asarray(pooled) * (0.34 * wash)
        return cp.asnumpy((paper + self.grain).clip(0, 255).astype(cp.uint8))


def painting(args):
    frames = compose(args.cut, args.out)
    if args.cut == "glaze":
        return (image for image, _, _ in frames)
    depths = depth_maps(frames)
    canvas = Canvas(any(fine for _, _, fine in frames), args.cut)
    return (canvas.render(i, frame, depths[i]) for i, frame in enumerate(frames))


def main():
    from dusk_score import CUE

    args = CUT["gpu_options"](__doc__)
    start = perf_counter()
    output = CUT["video_path"](args.out, f"dusk-gpu-{args.cut}.mp4")
    silent = CACHE / f"dusk-gpu-{args.cut}-silent.mp4"
    CUT["encode"](painting(args), silent, crf=20 if args.cut == "glaze" else 22)
    CUT["soundtrack"](silent, output, CUE)
    print(f"{output} rendered in {perf_counter() - start:.2f}s")


if __name__ == "__main__":
    main()
