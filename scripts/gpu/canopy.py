"""Lighting and flight through a shaded platform into low sunlight."""

from math import cos, exp, sin

import numpy as np

# Use the projected silhouettes to find feather edges facing the light. A
# second, wider tap lets direct light reach between the outer flight feathers.
SHADING = r"""
__device__ float silhouette(const unsigned char *s,int x,int y,int n) {
    if (x<0 || y<0 || x>=1024 || y>=640) return 0;
    float coverage=0;
    for(int i=0;i<n;++i) {
        int q=4*((i*1280+y*2)*2048+2*x)+3;
        coverage+=s[q]+s[q+4]+s[q+8192]+s[q+8196];
    }
    return coverage/(1020.f*n);
}
__device__ float rim(const unsigned char *s,int x,int y,int n,float a,float r) {
    if(a<.003f) return 0;
    float dx=(723-x)/(r+1), dy=(239-y)/(r+1);
    float front=silhouette(s,x+__float2int_rn(dx*1.45f),y+__float2int_rn(dy*1.45f),n);
    float far=silhouette(s,x+__float2int_rn(dx*4.4f),y+__float2int_rn(dy*4.4f),n);
    float back=silhouette(s,x-__float2int_rn(dx*2.2f),y-__float2int_rn(dy*2.2f),n);
    return a*(1-front)*(.16f+.84f*back)*(.55f+.45f*(1-far));
}
__device__ float shade(int channel,float lit,float ambient,float beam,
                       float edge,float alpha,float glint,float direct,float base) {
    float gold=channel==0?.43f:(channel==1?.77f:1.f);
    float shadow=ambient*(.122f+.062f*gold)+alpha*(7+12*gold);
    float transmission=direct*(.52f+.48f*glint);
    float pigment=shadow+transmission*(lit-shadow);
    float halo=edge*gold*(32+83*direct+72*beam);
    float scatter=alpha*base*(.036f+.105f*beam);
    return pigment+halo+scatter;
}
"""


def arrivals():
    # Leading birds cross two gaps in the roof before the slower stragglers.
    paths = [
        (0.21, 243, 53, 27, 4.2),
        (0.48, 226, -57, 21, 1.3),
        (0.87, 252, 139, 25, 2.3),
        (1.15, 213, -135, 17, 5.6),
        (1.38, 228, 24, 30, 0.8),
        (1.76, 241, -62, 20, 2.4),
        (2.11, 206, 105, 28, 1.8),
        (2.25, 242, -152, 20, 3.4),
        (2.68, 253, 41, 18, 4.7),
        (2.92, 227, -56, 25, 2.8),
        (3.44, 235, 143, 19, 5.4),
    ]
    return [(1, *b) for b in paths]


def location(t, bird):
    _, start, speed, height, _, phase = bird
    d = (t - start) * speed
    x = d + 17 * sin(phase + 0.006 * d) - 12 * sin(phase)
    y = 293 + 0.86 * height + 55 * cos(0.0054 * d + phase)
    y -= 63 * exp(-(((d - 430) / 226) ** 2))
    y += 21 * sin(0.008 * d + phase * 0.62) + 14 * sin(phase * 3 + 0.003 * d)
    return np.array([x, y])


def entrance(t, bird, timing=None):
    p = location(t, bird)
    v = (location(t + 0.06, bird) - location(t - 0.06, bird)) / 0.12
    _, _, _, _, scale, seed = bird
    size = (30 + 1.73 * scale) * (0.95 + 0.12 * sin(t * 0.94 + seed))
    beat = seed + (18.3 + 2.1 * cos(seed)) * t + 0.43 * sin(4 * t + seed)
    glide = max(0, sin(t * 3.05 + seed * 2)) ** 3 * 0.89
    if timing:
        beat, glide = timing
    bank = 0.49 + 0.32 * cos(2.35 * t + seed) + 0.24 * sin(seed + t * 1.2)
    angle = 0.85 * exp(-(((p[0] - 738) / 172) ** 2))
    # The body follows a shallower pitch than its climb. Wing lift supplies the rest.
    v[1] *= 0.58
    p[1] += 2.6 * cos(beat) * (1 - glide if timing else 1) * (1 - glide)
    return p, v, size, beat, bank, glide, angle
