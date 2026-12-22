# /// script
# requires-python = ">=3.13"
# dependencies = ["numpy", "opencv-python-headless", "imageio-ffmpeg", "cupy-cuda13x==14.3.0"]
# ///
"""CUDA transport of vorticity and mist, with a supersampled feather pass."""

import argparse
import sys
from pathlib import Path

import cupy as cp
import cv2
import numpy as np
from cadence import wingbeat
from canopy import SHADING, arrivals, entrance
from lens import illuminate
from passengers import Platform

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from dusk_magpies import FPS, LENGTH, airborne, encode, flock
from dusk_wings import Plumage

H, W = 320, 512
KERNEL = (
    SHADING
    + Path(__file__).with_name("flow.cu").read_text()
    + r"""
extern "C" __global__ void finish(const unsigned char* bg,const float* fluid,
    const unsigned char* shutter,unsigned char* out,int frames,float time,int canopy,int rimLight,float tilt) {
    int x=blockIdx.x*16+threadIdx.x, y=blockIdx.y*16+threadIdx.y;
    int p=y*1024+x, k=1024*640;
    float d=sample(fluid+2*320*512,.5f*x,.5f*y);
    float3 color=make_float3(0,0,0);
    float alpha=0;
    for(int f=0;f<frames;++f) for(int j=0;j<2;++j) for(int i=0;i<2;++i) {
        int q=4*(f*k*4+(2*y+j)*2048+2*x+i);
        color.x+=shutter[q]; color.y+=shutter[q+1]; color.z+=shutter[q+2];
        alpha+=shutter[q+3];
    }
    float scale=.25f/frames;
    alpha*=scale/255;
    unsigned hash=(p+73u)*2654435761u;
    float grain=(((hash^(hash>>16))&255)/255.f-.5f)*13.f;
    float haze=tanhf(d*.6f)*38;
    float bird[3]={color.x,color.y,color.z};
    // The fixed canopy cuts a moving fan of light across the platform.
    float dx=723-x, dy=y-239+tilt;
    float r=sqrtf(dx*dx+dy*dy);
    float angle=atan2f(dy,dx)-.24f*sinf(.55f*time);
    float shine=__expf(-r*r/67000.f);
    float shaft=0;
    if (time>=0 && dy>0) {
        float a=angle-.54f;
        float b=angle-1.17f;
        float c=angle-.28f;
        shaft=(.51f*__expf(-54*a*a)+.32f*__expf(-23*b*b)+.18f*__expf(-580*c*c));
        shaft*=__expf(-r/495.f)*fminf(1,dy/75.f);
    }
    float edge=rimLight ? rim(shutter,x,y,frames,alpha,r) : 0.f;
    float roof=(x+.58f*(y+tilt)-578.f)/198.f;
    float sun=fminf(1,fmaxf(0,.52f+.5f*roof));
    float direct=fminf(1,.04f+.61f*sun*sun*(3-2*sun)+.55f*shine+shaft*.48f);
    if(canopy) haze*=.22f;
    for(int j=0;j<3;++j) {
        float daylight=bg[p*3+j];
        float pigment=bird[j]*scale*.89f+alpha*(.09f*daylight+grain);
        if (time>=0) {
            float light=j==0?133.f:(j==1?212.f:255.f);
            daylight+=(light-daylight)*shaft;
            float thin=fminf(1.f,(color.x+color.y+color.z)*scale/490.f);
            float iridescence=shine*(j==0?.18f:(j==1?.87f:1.4f));
            pigment=bird[j]*scale*(.53f+.29f*shine+iridescence);
            pigment+=alpha*(.055f*daylight+grain+6.f)+thin*shine*light*.19f;
            if(canopy) pigment=shade(j,pigment,bird[j]*scale,shaft,edge,alpha,shine,direct,daylight);
            else haze*=.56f;
        }
        float scene=(daylight+haze)*(1-alpha)+pigment;
        out[p*3+j]=(unsigned char)fminf(255,fmaxf(scene,0));
    }
}
"""
)
flow = cp.RawKernel(KERNEL, "flow")
finish = cp.RawKernel(KERNEL, "finish")


class Wind:
    def __init__(self):
        self.a = cp.zeros((3, H, W), cp.float32)
        self.b = cp.empty_like(self.a)
        y, x = cp.meshgrid(cp.fft.fftfreq(H), cp.fft.rfftfreq(W), indexing="ij")
        self.k = cp.stack([x, y]).astype(cp.float32)
        self.k /= cp.maximum(1e-8, cp.linalg.norm(self.k, axis=0))

    def step(self, poses, t):
        force = []
        for p, v, size, phase, bank, glide, shine in poses:
            flap = np.sin(phase) * (1 - glide)
            force.append([*(p / 2), *v, 1 / np.clip(size * 0.139, 3, 17), flap])
        impulses = cp.asarray(np.array(force, dtype=np.float32))
        flow(
            (32, 20),
            (16, 16),
            (self.a, self.b, impulses, np.int32(len(force)), np.float32(t)),
        )
        # Remove the longitudinal velocity component after stirring the air.
        spectrum = cp.fft.rfft2(self.b[:2])
        spectrum -= self.k * cp.sum(spectrum * self.k, axis=0, keepdims=True)
        self.b[:2] = cp.fft.irfft2(spectrum)
        self.a, self.b = self.b, self.a


class Ink(Plumage):
    def paint(self, points, color):
        poly = self.p + np.asarray(points) @ self.basis
        color = color * (1 - self.fog) + self.fog * np.array([176, 208, 221])
        cv2.fillPoly(self.image, [np.int32(poly * 32)], (*color, 255), cv2.LINE_AA, 4)


def fly(t, birds, close, rhythm=False):
    timing = wingbeat(t, rhythm) if rhythm else None
    if close == 2:
        for bird in arrivals():
            pose = entrance(t, bird, timing)
            if -150 < pose[0][0] < 1174:
                yield pose
    for p, v, size, phase, bank, glide, shine in airborne(t, birds):
        if close:
            if size > 44:
                size *= 1.38
                p[1] += 45
            else:
                size = 30 + 1.73 * size
                phase *= 0.79
                p[1] = 294 + (p[1] - 285) * 0.86
        if timing:
            phase, glide = timing
        yield p, v, size, phase, bank, glide, shine


def exposure(layers, birds, t, close, rhythm):
    blur = 0.186 if close == 2 else 0.102
    for sheet, offset in zip(layers, (-blur, 0, blur), strict=True):
        sheet.fill(0)
        for pose in sorted(
            fly(t + offset / FPS, birds, close, rhythm), key=lambda b: b[2]
        ):
            Ink(sheet, *pose).draw()
        if close == 2:
            cv2.GaussianBlur(sheet, (5, 5), 1.05, dst=sheet)


def backdrop(station):
    if station:
        photo = cv2.imread("originals/dusk-station.png")
        return cv2.resize(photo[56:516], (1024, 640), interpolation=cv2.INTER_CUBIC)
    return cv2.resize(
        cv2.imread("originals/dusk-petronell.png"),
        (1024, 640),
        interpolation=cv2.INTER_AREA,
    )


def platform_flock():
    # Stagger three flight corridors so the larger silhouettes can pass each other.
    rng = np.random.default_rng(19)
    for direction, start, count in [(1, 0.04, 13), (-1, 4.56, 7)]:
        for i in range(count):
            lane = (i % 3) - 1
            entry = start + i * 0.246 + rng.uniform(-0.036, 0.036)
            rate = rng.uniform(218, 233) if direction == 1 else rng.uniform(243, 276)
            height = lane * 110 + rng.uniform(-13, 13)
            yield (
                direction,
                entry,
                rate,
                height,
                rng.uniform(16, 30),
                rng.uniform(0, 6.28),
            )


def frames(station=False, close=False, rim_light=True, rhythm=False, passengers=False):
    platform = Platform() if passengers or close == 1 else None
    base = cp.asarray(backdrop(station))
    out = cp.empty_like(base)
    lit = cp.empty_like(base)
    wind = Wind()
    birds = list(platform_flock() if close else flock())
    if close == 2:
        birds = [b for b in birds if b[0] < 0]
    layers = np.zeros((3, 1280, 2048, 4), np.uint8)
    for i in range(round(LENGTH * FPS)):
        t = i / FPS
        wind.step(fly(t, birds, close, rhythm), t)
        exposure(layers, birds, t, close, rhythm)
        top = platform.draw(base, t) if platform else 56
        if close:
            illuminate(base, lit, t / LENGTH, top, platform.plate if platform else None)
        finish(
            (64, 40),
            (16, 16),
            (
                lit if close else base,
                wind.a,
                cp.asarray(layers),
                out,
                np.int32(len(layers)),
                np.float32(t if station else -1),
                np.int32(close == 2),
                np.int32(close == 2 and rim_light),
                np.float32((top - 56) / 0.71875),
            ),
        )
        yield cp.asnumpy(out)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    for flag, description in [
        ("station", "Film the birds against the platform at sunset"),
        (
            "halos",
            "Larger birds, walking passengers and moving lens flare at the station",
        ),
        ("canopy", "Shade the flock under the station roof"),
        ("no-rim", "Keep the canopy shadows without the feather rim light"),
        ("rhythm", "Time two flaps and a glide to each piano figure"),
        ("passengers", "Add walking passengers to the rhythmic flock"),
        ("half-time", "Stretch the two flaps and glide across two piano figures"),
        ("double-time", "Two flap pairs per piano figure with walking passengers"),
    ]:
        parser.add_argument(f"--{flag}", action="store_true", help=description)
    args = parser.parse_args()
    if args.half_time and args.double_time:
        parser.error("Choose a single wingbeat speed")
    args.passengers = args.passengers or args.double_time
    rhythm = 2 if args.half_time else int(args.rhythm or args.passengers)
    if args.double_time:
        rhythm = 0.5
    args.no_rim = args.no_rim or bool(rhythm)
    canopy = args.canopy or args.no_rim
    station = args.station or args.halos
    filename = "39-dusk-magpies-station.mp4" if station else "37-dusk-magpies-cuda.mp4"
    if args.halos:
        filename = "41-dusk-magpies-halos.mp4"
    if args.canopy:
        filename = "42-dusk-magpies-canopy.mp4"
    if args.no_rim:
        filename = "43-dusk-magpies-no-rim.mp4"
    if args.rhythm:
        filename = "44-dusk-magpies-rhythm.mp4"
    if args.passengers:
        filename = "45-dusk-magpies-passengers.mp4"
    if args.half_time:
        filename = "46-dusk-magpies-half-time.mp4"
    if args.double_time:
        filename = "47-dusk-magpies-double-time.mp4"
    encode(
        frames(
            station or canopy,
            2 if canopy else int(args.halos),
            rim_light=not args.no_rim,
            rhythm=rhythm,
            passengers=args.passengers,
        ),
        Path("examples") / filename,
    )
