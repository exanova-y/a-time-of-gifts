#pragma once
#include <cuda_runtime.h>

namespace water {
using Byte = unsigned char;

__device__ float mix(float a, float b, float t) { return a + (b - a) * t; }
__device__ float ramp(float a, float b, float x) {
    float t = __saturatef((x - a) / (b - a));
    return t * t * (3 - 2 * t);
}
__device__ float square(float x) { return x * x; }
__device__ float bell(float x) { return __expf(-square(x)); }

__device__ float random01(unsigned v) {
    v ^= v >> 16;
    v *= 0x7feb352du;
    v ^= v >> 15;
    v *= 0x846ca68bu;
    return (v ^ (v >> 16)) * 2.32830644e-10f;
}

__device__ float noise(float x, float y) {
    int i = __float2int_rd(x), j = __float2int_rd(y);
    unsigned key = i + j * 3571u;
    float u = ramp(0, 1, x - i), v = ramp(0, 1, y - j);
    return mix(mix(random01(key), random01(key + 1), u),
               mix(random01(key + 3571), random01(key + 3572), u), v);
}

__device__ int offset(int x, int y) {
    return (min(639, max(0, y)) * 1024 + min(1023, max(0, x))) * 3;
}

__device__ float sample(const Byte* src, float x, float y) {
    x = fminf(1022.9999f, fmaxf(0, x));
    y = fminf(638.9999f, fmaxf(0, y));
    const Byte* p = src + (int(y) * 1024 + int(x)) * 3;
    return mix(mix(p[0], p[3], x - int(x)), mix(p[3072], p[3075], x - int(x)), y - int(y));
}

// Suppress isolated frozen flakes without dimming the lamps or smearing masonry.
__device__ float thaw(const Byte* src, int x, int y, int r, float value) {
    float a = src[offset(x - r, y)], b = src[offset(x + r, y)];
    float c = src[offset(x, y - r)], d = src[offset(x, y + r)];
    float hi = fmaxf(fmaxf(a, b), fmaxf(c, d));
    float lo = fminf(fminf(a, b), fminf(c, d));
    float weight = ramp(6, 23, value - hi) * ramp(57, 17, hi - lo);
    return mix(value, hi + 5, .73f * weight);
}

// Advect a seeded field. Cell boundaries travel with the flakes, avoiding a
// reset at the top of the picture. Wind and focus change with distance.
__device__ float snow(float x, float y, float t, float period, float speed, float radius) {
    float sway = .23f * sinf(1.1f * t + .006f * y) + .19f * sinf(.43f * t - .008f * y);
    float u = (x + speed * (.23f * t + sway)) / period;
    float v = (y - speed * t) / period;
    int col = __float2int_rd(u), row = __float2int_rd(v);
    float sum = 0;
    for (int i = col - 1; i <= col + 1; ++i) {
        for (int j = row - 1; j <= row + 1; ++j) {
            unsigned key = i + j * 3571u + unsigned(period) * 15307u;
            float size = random01(key + 97139);
            float angle = size * 19 + t * (1.2f + random01(key + 4971));
            float dx = u - i - random01(key) + .16f * sinf(angle);
            float dy = v - j - random01(key + 119) + .08f * cosf(.83f * angle);
            if (fabsf(dx) > .23f || fabsf(dy) > .25f) continue;
            float scale = period / (radius * (.56f + .86f * size));
            float d = square((dx + .16f * dy) * scale) + square(dy * scale * .74f);
            sum += __expf(-d) * (.5f + .23f * size + .2f * sinf(angle * 1.31f));
        }
    }
    return sum;
}

__device__ float snowfall(float x, float y, float t) {
    return .28f * snow(x, y, t, 21, 30, .94f)
         + .49f * snow(x, y, t, 42, 54, 1.54f)
         + .64f * snow(x, y, t, 77, 92, 2.36f)
         + .45f * snow(x, y, t, 142, 156, 4.7f);
}

// Signed distances in the original photographs keep ropes, hulls and
// embankments stationary as the reflected lights ripple beneath them.
__device__ float thames(float x, float y) {
    float left = fmaxf(189 + .164f * (y - 269), 310 - 2.77f * (y - 226));
    float right = 231 + .14f * fmaxf(0, x - 581);
    return ramp(0, 13, x - left) * ramp(0, 9, y - right);
}

__device__ float harbour(float x, float y) {
    float bank = mix(388, 356, ramp(445, 470, x));
    float m = ramp(bank, bank + 22, y) * ramp(19, 26, fabsf(x - 118));
    float rim = fminf(440, 445 - .19f * (x - 469));
    float edge = fmaxf(rim - y, fmaxf(372 - x, x - 716));
    edge = fmaxf(edge, y - 545 + .22f * fmaxf(0, x - 490));
    m *= ramp(1, 10, edge);
    m *= ramp(1, 8, fmaxf(y - 447, fmaxf(548 - x, x - 673)));
    m *= ramp(1, 10, fmaxf(729 - x, 411 - y));
    m *= ramp(1, 9, fmaxf(790 - x, 350 - y));
    m *= ramp(0, 16, 666 - .442f * (x - 436) - y);
    float rope = fabsf(x - 373 + 1.14f * (y - 444));
    if (y > 440 && y < 560) m *= ramp(12, 22, rope);
    if (y > 441) m *= ramp(3, 9, fabsf(x - 377));
    if (y > 520) m *= ramp(22, 32, fabsf(x - 466 + .91f * (y - 550)));
    return m;
}

__device__ float mist(float x, float y, float t) {
    float u = x - t * 17, v = y + 9 * sinf(.013f * x - .6f * t);
    float curl = noise(u / 72, v / 34 + .06f * t) - .5f;
    float cloud = noise(u / 139 + curl, v / 34 + curl);
    float detail = noise((x - t * 24) / 44, v / 19 + .08f * t);
    float veil = .62f * cloud + .25f * detail + .13f * noise(u / 16, v / 8);
    float surface = bell((y - 344) / 60) * (.06f + .22f * ramp(.19f, .78f, veil));
    float upper = bell((y - 225) / 95) * noise((x - t * 9) / 250, y / 64) * .095f;
    float front = ramp(54, 25, fabsf(x - 118)) * ramp(290, 315, y);
    return (surface + upper) * (1 - front) * ramp(413, 380, y);
}

__device__ float3 ripples(float x, float y, float t, float depth, float mask) {
    if (mask <= 0) return make_float3(0, 0, 0);
    float wave = sinf(x * .058f + y * .55f - t * 2.14f);
    float crest = sinf(y * 1.23f + .048f * x + 3.3f * t + wave);
    float swell = sinf(x * .026f - y * .32f + t * 1.33f);
    float dx = mask * (depth + .37f) * (1.03f * wave + .79f * swell);
    float dy = mask * (.75f + depth) * (.37f * wave + .15f * crest + .34f * swell);
    return make_float3(dx, dy, mask * (.16f * crest + .11f * wave));
}

__global__ void animate(bool london, const Byte* src, Byte* out, float t) {
    int x = blockIdx.x * 16 + threadIdx.x, y = blockIdx.y * 16 + threadIdx.y;
    int index = offset(x, y);
    float scale = london ? 414.f / 640 : 669.f / 640;
    float u = (x - 511.5f) * scale + (london ? 367.5f : 599);
    float v = (y + .5f) * scale - .5f;
    float mask = london ? thames(u, v) : harbour(u, v);
    float depth = __saturatef((v - (london ? 228 : 350)) / (london ? 168 : 277));
    float3 wave = ripples(x, y, t, depth, mask);
    float flakes = london ? snowfall(x, y, t) : 0;
    float haze = london ? 0 : mist(u, v, t);
    float gold = ramp(5, 52, float(src[index + 2]) - src[index]);
    for (int c = 0; c < 3; ++c) {
        float color = mask > 0 ? sample(src + c, x + wave.x, y + wave.y) : src[index + c];
        color += wave.z * (9 + 69 * gold);
        if (london) {
            float cleaned = thaw(src + c, x, y, 3, color);
            cleaned = thaw(src + c, x, y, 6, cleaned);
            color = mix(color, cleaned, (1 - gold) * (1 - mask));
            float tint = c == 0 ? 237 - gold * 55 : (c == 1 ? 241 : 247);
            color = mix(color, tint, __saturatef(flakes));
        } else {
            color = mix(color, 193 - 4 * c, haze);
        }
        out[index + c] = __float2uint_rn(fminf(255, fmaxf(0, color)));
    }
}

inline void draw(bool london, const Byte* src, Byte* out, float seconds, float /*progress*/) {
    animate<<<dim3(64, 40), dim3(16, 16)>>>(london, src, out, seconds);
}
} // namespace water
