#pragma once
#include "camera.cuh"
#include "../magpies/device.cuh"
#include <algorithm>
#include <random>
#include <vector>

namespace aerial {
// One mark per texel: offset to the brush's centre, pigment and ridge height.
constexpr int span = 2048;
using Dabs = std::vector<float4>;

inline Dabs strokes() {
    Dabs sheet(span*span/2, float4{});
    std::mt19937 engine(56);
    auto unit = [&] { return std::generate_canonical<float,24>(engine); };
    for (int i = 0; i < 52000; ++i) {
        float scale = i < 22000 ? 1 : i < 40000 ? .62f : .36f;
        float x = unit()*span, y = unit()*span/2, len = scale*(20+26*unit()), wide = len*(.26f+.20f*unit());
        float angle = .42f*sinf(x*6.2832f/span*3 + 2*sinf(y*6.2832f*2/span)) + 1.1f*(unit()-.5f);
        float c = cosf(angle), s = sinf(angle), bend = unit()-.5f, tint = unit()-.5f;
        for (int v = y-len; v <= y+len; ++v) for (int u = x-len; u <= x+len; ++u) {
            float a = ((u-x)*c+(v-y)*s)/len, b = ((v-y)*c-(u-x)*s)/wide + bend*a*a;
            float hair = sinf(b*13+i)*.6f + sinf(b*29+i*3)*.4f;
            if (a*a*a*a + b*b > .86f+.14f*hair) continue;
            int row = (v+span/2)%(span/2), col = (u+span)%span;
            sheet[row*span+col] = {x-u, y-v, tint, .5f*hair - .6f*b};
        }
    }
    return sheet;
}

inline __device__ float random01(unsigned v) {
    v ^= v >> 16; v *= 0x7feb352du;
    v ^= v >> 15; v *= 0x846ca68bu;
    return (v ^ (v >> 16)) * 2.32830644e-10f;
}

inline __device__ float lattice(float3 p) {
    int i = __float2int_rd(p.x), j = __float2int_rd(p.y), k = __float2int_rd(p.z);
    float u = p.x-i, v = p.y-j, w = p.z-k;
    u *= u*(3-2*u); v *= v*(3-2*v); w *= w*(3-2*w);
    float c[2];
    for (int n = 0; n < 2; ++n) {
        unsigned key = i*73856093u ^ (k+n)*83492791u;
        unsigned next = (i+1)*73856093u ^ (k+n)*83492791u;
        unsigned low = j*19349663u, high = (j+1)*19349663u;
        c[n] = mix(mix(random01(key^low), random01(next^low), u),
                   mix(random01(key^high), random01(next^high), u), v);
    }
    return mix(c[0], c[1], w);
}

struct Air {
    float time, cover;  // Seconds since the camera left the painting; share of cloud drawn in.
};

// How far a point lies outside the part of the valley that was painted.
inline __device__ float beyond(float3 p) {
    float3 q = painter().project(p);
    if (q.z < .05f) return 1;
    float x = fabsf(q.x-width/2)/(width/2), y = fabsf(q.y-height/2)/(height/2);
    return ramp(.8f, 1.35f, fmaxf(x,y));
}

// Blue summits rise through the cloud beyond the painting.
inline __device__ float summit(float x, float z) {
    if (z < 3.2f) return 0;
    float n = lattice({x*.55f+3.7f, 2.5f, z*.42f}), m = lattice({x*1.7f, 7.5f, z*1.3f+1});
    float ridge = 1-fabsf(2*lattice({x*3.6f, 4.5f, z*2.2f})-1);
    return ramp(3.2f,6,z) * fmaxf(0, 2.1f*(n-.47f) + .34f*(m-.5f) + .13f*ridge);
}

constexpr float ceiling = 1.06f;

// Thin scarves of cloud drift at the height of the flock.
inline __device__ float scarf(float3 p, float time) {
    float layer = 1-fabsf(p.y-.87f)/.17f;
    if (layer <= 0) return 0;
    float3 q{p.x*1.5f + .16f*time, p.y*3.2f, p.z*1.7f+4};
    float n = .55f*lattice(q) + .30f*lattice(q*2.7f) + .15f*lattice(q*6.3f);
    return 9*fmaxf(0, n-.53f)*layer*ramp(.35f,.9f,p.z)*(1-ramp(2.6f,4,p.z));
}

// Rounded towers stand over long banks. The ground shows through between them.
inline __device__ float density(float3 p, Air air) {
    if (p.y < 0 || p.y > ceiling) return 0;
    float x = p.x + .045f*air.time, z = p.z - .012f*air.time;
    float bank = lattice({x*1.05f+5, .5f, z*.75f}), tower = lattice({x*2.7f, 3.5f, z*2.1f+2});
    float outside = beyond({p.x,0,p.z});
    float top = .95f*(bank-mix(.60f,.36f,outside)) + .34f*(tower-.42f);
    top = fminf(top, .52f);
    if (p.y > top+.12f) return air.cover*scarf(p,air.time);
    float3 q{x*5.2f, p.y*7.5f - .05f*air.time, z*5.2f};
    float billow = .56f*fabsf(2*lattice(q)-1) + .29f*fabsf(2*lattice(q*2.1f)-1) + .15f*fabsf(2*lattice(q*4.3f)-1);
    return air.cover * 46 * fminf(.5f, fmaxf(0, top - p.y + .20f*(billow-.36f)));
}
} // namespace aerial
