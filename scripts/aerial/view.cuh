#pragma once
#include "clouds.cuh"

namespace aerial {
using Byte = unsigned char;
constexpr int pixels = width*height;

struct Scene {
    const Byte *from, *to;      // Neighbouring frames of the painting, and the mix between them.
    float blend;
    const float* relief;        // Inverse distance added to the ground plane.
    const float4* marks;
    Air air;
};

inline __device__ float bilinear(const float* f, float x, float y) {
    x = fminf(width-1.001f, fmaxf(0,x)); y = fminf(height-1.001f, fmaxf(0,y));
    int i = x, j = y; f += j*width+i;
    return mix(mix(f[0],f[1],x-i), mix(f[width],f[width+1],x-i), y-j);
}

inline __device__ float3 texel(const Byte* f, float x, float y) {
    x = fminf(width-1.001f, fmaxf(0,x)); y = fminf(height-1.001f, fmaxf(0,y));
    int i = x, j = y; f += 3*(j*width+i);
    float u = x-i, v = y-j, c[3];
    for (int k = 0; k < 3; ++k)
        c[k] = mix(mix(f[k],f[k+3],u), mix(f[k+3*width],f[k+3*width+3],u), v);
    return {c[0],c[1],c[2]};
}

// Inverse distance from the painter's eye to the ground through a pixel of the painting.
inline __device__ float ground(const float* relief, float x, float y) {
    float plane = sinf(tilt) + cosf(tilt)*(y-height/2)/focal;
    float out = fmaxf(fabsf(x-width/2)/(width/2), fabsf(y-height/2)/(height/2));
    return plane + bilinear(relief,x,y)*(1-ramp(1,1.6f,out));
}

struct Hit { float distance; float2 at; };

inline __device__ bool under(const Scene& s, float3 p, float2& at) {
    float3 q = painter().project(p);
    at = {q.x,q.y};
    if (q.z < .02f) return p.y < 0;
    return 1/q.z < ground(s.relief,q.x,q.y) || p.y < s.air.cover*summit(p.x,p.z);
}

inline __device__ Hit terrain(const Scene& s, float3 eye, float3 ray) {
    float2 at{};
    float near = 1/.5f, far = near;
    for (int i = 1; i <= 220; ++i) {
        far = mix(1/.5f, 1/40.f, i/220.f);
        if (under(s, eye+ray*(1/far), at)) break;
        if (i == 220) return {60, at};
        near = far;
    }
    for (int i = 0; i < 9; ++i) {
        float w = .5f*(near+far);
        (under(s, eye+ray*(1/w), at) ? far : near) = w;
    }
    return {1/far, at};
}

inline __device__ float3 sky(float3 ray) {
    float h = ray.y/sqrtf(dot(ray,ray));
    float3 low{182,212,232}, high{150,112,78};
    float3 c = mix(low, high, ramp(-.03f,.20f,h));
    // Long streaks of high cloud, thinned towards the horizon.
    float a = atan2f(ray.x,ray.z), v = 1/(h+.09f);
    float veil = lattice({a*5, v*1.7f, 1.5f})*.6f + lattice({a*13+v, v*4.1f, 8.5f})*.4f;
    c = mix(c, {196,222,240}, .85f*ramp(.40f,.72f,veil));
    float sun = __expf(-((ray.x/ray.z-.30f)*(ray.x/ray.z-.30f)*5 + (h-.06f)*(h-.06f)*60));
    return mix(c, {176,232,255}, .75f*sun);
}

// The painted valley, or the open sky above it.
__global__ void backdrop(Scene s, Camera cam, float3* image, float* reach) {
    int x = blockIdx.x*16+threadIdx.x, y = blockIdx.y*16+threadIdx.y, i = y*width+x;
    float3 ray = cam.ray(x,y);
    Hit hit = terrain(s, cam.eye, ray);
    reach[i] = hit.distance;
    float yaw = atan2f(cam.ahead.x,cam.ahead.z), pitch = asinf(cam.ahead.y);
    float4 mark = s.marks[(__float2int_rd(y-focal*pitch)&(span/2-1))*span + (__float2int_rd(x+focal*yaw)&(span-1))];
    float tone = 14*mark.z + 5*mark.w;
    float3 far = sky(cam.ray(x+mark.x,y+mark.y)) + float3{tone-5*mark.z,tone,tone+7*mark.z};
    if (hit.distance >= 60) { image[i] = far; return; }
    // Fold the painting where the camera sees past its frame.
    auto fold = [](float a, float n) { a = fabsf(a); a = fmodf(a,2*n); return a < n ? a : 2*n-a; };
    auto past = [](float a, float n) { return fmaxf(0,-a)+fmaxf(0,a-n); };
    // Shear the fold so no shape faces its own reflection.
    float u = fold(hit.at.x + .9f*past(hit.at.y,height-1), width-1);
    float v = fold(hit.at.y, height-1);
    float3 c = mix(texel(s.from,u,v), texel(s.to,u,v), s.blend);
    float3 p = cam.eye + ray*hit.distance;
    float rock = ramp(.05f,.35f,p.y) * ramp(3.2f,4.5f,p.z) * s.air.cover;
    // Light from the right models the spurs. Loaded marks follow their slopes.
    float3 m = cam.eye + cam.ray(x+mark.x,y+mark.y)*hit.distance;
    float edge = summit(m.x+.05f,m.z) - summit(m.x-.05f,m.z);
    float gully = lattice({m.x*4.5f+m.y*3, m.y*2.5f, m.z*2.5f}) - .5f;
    float3 blue = mix({98,62,34}, {158,160,142}, __saturatef(.36f-5.5f*edge+.55f*gully));
    blue = mix(blue, {178,196,204}, .75f*(1-ramp(.10f,.42f,p.y))) + float3{tone,tone,tone};
    c = mix(c, blue, rock);
    float haze = s.air.cover * (1-__expf(-.05f*fmaxf(0,hit.distance-3)));
    image[i] = mix(c, far, haze);
}

// Paint the cloud between two distances over what lies behind it.
__global__ void march(Scene s, Camera cam, float near, float far, const float* reach, float3* image) {
    int x = blockIdx.x*16+threadIdx.x, y = blockIdx.y*16+threadIdx.y, i = y*width+x;
    // Marks stay with the direction of view, so they drift with the turn of the head.
    float yaw = atan2f(cam.ahead.x,cam.ahead.z), pitch = asinf(cam.ahead.y);
    int u = __float2int_rd(x+focal*yaw) & (span-1), v = __float2int_rd(y-focal*pitch) & (span/2-1);
    float4 mark = s.marks[v*span+u];
    float3 ray = cam.ray(x+mark.x, y+mark.y);
    far = fminf(far, reach[i]);
    if (near >= far) return;
    float3 sun{.74f,.42f,.52f};
    float3 light{0,0,0};
    float clear = 1, t = near;
    float jitter = random01(u*7919u+v*104729u);
    for (int k = 0; k < 160 && t < far && clear > .015f; ++k) {
        float step = .012f+.018f*t;
        float3 p = cam.eye + ray*(t+step*jitter);
        t += step;
        if (p.y > ceiling) {
            if (ray.y >= 0) break;
            continue;
        }
        float d = density(p,s.air);
        if (d <= 0) continue;
        float shade = density(p+sun*.05f,s.air) + density(p+sun*.13f,s.air) + 1.4f*density(p+sun*.27f,s.air);
        float lit = __expf(-.085f*shade) * (.70f+.30f*ramp(0,.4f,p.y));
        float3 c = mix({142,112,86}, {202,232,252}, lit);
        c = mix(c, sky(ray), 1-__expf(-.045f*t));
        float a = 1-__expf(-d*step*1.25f);
        light = light + c*(a*clear);
        clear *= 1-a;
    }
    float opacity = 1-clear;
    float tone = opacity*(15*mark.z + 5*mark.w);
    float3 tint{tone-7*mark.z*opacity, tone, tone+9*mark.z*opacity};
    image[i] = image[i]*clear + light + tint;
}

// Lay feathers over the image. Three exposures of the wings share one shutter.
__global__ void perch(const uchar4* shutter, float distance, float cover, float3* image) {
    int x = blockIdx.x*16+threadIdx.x, y = blockIdx.y*16+threadIdx.y, i = y*width+x;
    float4 sum{};
    for (int f = 0; f < 3; ++f) for (int j = 0; j < 4; ++j) {
        uchar4 p = shutter[(f*2*height + 2*y+j/2)*2*width + 2*x+j%2];
        sum.x += p.x; sum.y += p.y; sum.z += p.z; sum.w += p.w;
    }
    float alpha = sum.w/(12*255), haze = 1-__expf(-.06f*distance);
    float3 bird{sum.x/12*1.02f, sum.y/12*1.08f, sum.z/12*1.12f};
    bird = mix(bird, float3{180,206,220}*alpha, haze);
    image[i] = image[i]*(1-alpha) + bird;
}

__global__ void expose(const float3* image, Byte* out) {
    int x = blockIdx.x*16+threadIdx.x, y = blockIdx.y*16+threadIdx.y, i = y*width+x;
    const float* c = &image[i].x;
    for (int k = 0; k < 3; ++k) out[3*i+k] = fminf(255, fmaxf(0, c[k]+.5f));
}
} // namespace aerial
