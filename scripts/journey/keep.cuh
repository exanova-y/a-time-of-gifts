#pragma once
#include <cuda_runtime.h>

namespace keep {
__device__ float ease(float t) {
    t = __saturatef(t);
    return t * t * (3 - 2 * t);
}

__device__ float random(int x, int y) {
    unsigned n = x * 1597334677u + y * 3812015801u;
    n = (n ^ (n >> 16)) * 2246822519u;
    return (n ^ (n >> 13)) * 2.3283064e-10f;
}

__device__ float mist(float x, float y) {
    int i = __float2int_rd(x), j = __float2int_rd(y);
    float u = ease(x-i), v = ease(y-j);
    return (1-v) * ((1-u)*random(i,j) + u*random(i+1,j))
         + v * ((1-u)*random(i,j+1) + u*random(i+1,j+1));
}

__device__ float smoke(float x, float y, float t) {
    // Follow the chimney updraught before the wind pulls it to the left.
    float h = 504 - y;
    float drift = .47f * h + .25f * h * sinf(h*.031f-t*1.4f);
    float radius = 4 + .18f * h;
    if (h <= 0 || h > 230) return 0;
    float dx = (x - 578 + drift) / radius;
    float curl = mist(x*.04f + t*.65f, (h - t*46)*.044f);
    dx += (curl-.5f)*1.3f;
    return ease(h/13) * __expf(-dx*dx-h*.013f) * (.16f + .45f*curl);
}

__device__ float haze(float x, float y, float t) {
    float u = (x + t*42) / 263, v = y / 88;
    float fog = .63f * mist(u, v) + .26f * mist(2*u+t*.1f, 2*v) + .11f * mist(6*u, 6*v);
    float veil = .33f * ease((fog-.28f)*1.8f) * ease((920-y)/360);
    return veil + smoke(x,y,t);
}

__global__ void draw(const unsigned char* src, unsigned char* out, float t, float p) {
    int x = blockIdx.x*16 + threadIdx.x, y = blockIdx.y*16 + threadIdx.y;
    // Raise the view from the yellow coat to the towers as the smoke rises.
    float u = (x+.5f)*1080/1024-.5f;
    float v = (y+.5f)*675/640-.5f + 513 - 428*ease((p-.12f)/.79f);
    int i = (int(v)*1080+int(u))*3;
    float a = u-int(u), b = v-int(v);
    float fog = haze(u,v,t);
    for (int c = 0; c < 3; ++c) {
        const auto* q = src+i+c;
        float color = (1-b)*((1-a)*q[0]+a*q[3]) + b*((1-a)*q[3240]+a*q[3243]);
        float sky = 214 - 9*c;
        out[(y*1024+x)*3+c] = color + fog*(sky-color)+.5f;
    }
}
} // namespace keep
