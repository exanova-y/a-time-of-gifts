#pragma once
#include "wind.cuh"
#include "../gpu/lens.cu"

struct Light { float shaft, shine, direct; };

// The fixed canopy cuts a moving fan of light across the platform.
__device__ Light sunlight(float x, float y, float time) {
    float dx = 723 - x, dy = y - 239;
    float r = sqrtf(dx * dx + dy * dy);
    float angle = atan2f(dy, dx) - .24f * sinf(.55f * time);
    float shine = __expf(-r * r / 67000.f);
    float shaft = 0;
    if (dy > 0) {
        float a = angle - .54f, b = angle - 1.17f, c = angle - .28f;
        shaft = .51f * __expf(-54*a*a) + .32f * __expf(-23*b*b) + .18f * __expf(-580*c*c);
        shaft *= __expf(-r / 495.f) * fminf(1, dy / 75.f);
    }
    float roof = (x + .58f * y - 578.f) / 198.f;
    float sun = fminf(1, fmaxf(0, .52f + .5f * roof));
    float direct = fminf(1, .04f + .61f*sun*sun*(3-2*sun) + .55f*shine + shaft*.48f);
    return {shaft, shine, direct};
}

__device__ float4 integrate(const uchar4* shutter, int x, int y) {
    float4 sum = {};
    for (int f = 0; f < 3; ++f) for (int j = 0; j < 2; ++j) for (int i = 0; i < 2; ++i) {
        auto v = shutter[((f * 1280 + 2*y + j) * 2048) + 2*x + i];
        sum.x += v.x;
        sum.y += v.y;
        sum.z += v.z;
        sum.w += v.w;
    }
    return {sum.x/12, sum.y/12, sum.z/12, sum.w/(12*255)};
}

__global__ void composite(const unsigned char* bg, const float* fluid, const uchar4* shutter,
                          unsigned char* out, float time, float tilt) {
    int x = blockIdx.x * 16 + threadIdx.x, y = blockIdx.y * 16 + threadIdx.y;
    int p = y * 1024 + x;
    float haze = tanhf(sample(fluid + 2*air::pixels, .5f*x, .5f*y) * .6f) * 8.36f;
    float4 pixel = integrate(shutter, x, y);
    float bird[] = {pixel.x, pixel.y, pixel.z}, alpha = pixel.w;
    float thin = fminf(1.f, (pixel.x + pixel.y + pixel.z) / 490.f);
    unsigned hash = (p + 73u) * 2654435761u;
    float grain = (((hash ^ (hash >> 16)) & 255) / 255.f - .5f) * 13.f;
    Light sun = sunlight(x, y + tilt, time);
    for (int j = 0; j < 3; ++j) {
        float light = j == 0 ? 133.f : (j == 1 ? 212.f : 255.f);
        float daylight = bg[p*3+j] + (light - bg[p*3+j]) * sun.shaft;
        float iridescence = sun.shine * (j == 0 ? .18f : (j == 1 ? .87f : 1.4f));
        float lit = bird[j] * (.53f + .29f * sun.shine + iridescence);
        lit += alpha * (.055f * daylight + grain + 6.f) + thin * sun.shine * light * .19f;
        float gold = j == 0 ? .43f : (j == 1 ? .77f : 1.f);
        float shadow = bird[j] * (.122f + .062f * gold) + alpha * (7 + 12 * gold);
        float pigment = shadow + sun.direct * (.52f + .48f * sun.shine) * (lit - shadow);
        float scatter = alpha * daylight * (.036f + .105f * sun.shaft);
        float scene = (daylight + haze) * (1 - alpha) + pigment + scatter;
        out[p*3+j] = (unsigned char)fminf(255, fmaxf(scene, 0));
    }
}
