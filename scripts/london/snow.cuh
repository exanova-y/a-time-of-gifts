#pragma once
#include "../journey/water.cuh"

namespace londonSnow {

// A near flake carries its own sway. Stretch the soft footprint along its
// instantaneous velocity to integrate a short shutter without strobing.
__device__ inline float foreground(float x, float y, float t, float gust,
                                   unsigned spacing, float fall, float radius) {
    float u = (x + fall * (.29f * t + gust)) / spacing;
    float v = (y - fall * t) / spacing;
    int col = __float2int_rd(u), row = __float2int_rd(v);
    float sum = 0;
    for (int i = col - 1; i <= col + 1; ++i) {
        for (int j = row - 1; j <= row + 1; ++j) {
            unsigned key = i + j * 3529u + spacing * 9767u;
            float dx = (u - i - water::random01(key)) * spacing;
            float dy = (v - j - water::random01(key + 173)) * spacing;
            if (fabsf(dx) > .45f * spacing || fabsf(dy) > .45f * spacing) continue;
            float size = water::random01(key + 4099);
            float angle = 6.28f * water::random01(key + 23) + t * (.95f + size);
            dx += .13f * spacing * sinf(angle);
            dy += .08f * spacing * cosf(angle * .79f);
            float r = radius * (.72f + .56f * size);
            float blur = fall * .012f;
            float across = dx + dy * (.21f + .12f * cosf(angle));
            float d = water::square(across / r) + dy * dy / (r * r + blur * blur);
            float opacity = .69f - .25f * size + .11f * sinf(angle * 1.63f);
            sum += opacity * __expf(-d);
        }
    }
    return sum;
}

__device__ inline float coverage(float x, float y, float seconds, float wind, float nearDepth) {
    // Wind is a displacement cue. Keep the wave fronts travelling across
    // the fixed view, with increasingly wide lateral excursions up close.
    float t = seconds;
    float front = .0041f * x + .0034f * y + 1.08f * t;
    float gust = .13f * sinf(front) + .065f * sinf(.71f * t - .005f * y) - .067f * wind;
    float flurry = water::noise(.004f * x + .17f * t, .005f * y - .24f * t);
    float far = .29f * water::snow(x + 21 * gust, y, t, 17, 26, .86f)
              + .39f * water::snow(x + 39 * gust, y, t, 29, 41, 1.23f);
    float middle = .60f * water::snow(x + 57 * gust, y, t, 46, 66, 1.71f)
                 + .68f * water::snow(x + 69 * gust, y, t, 72, 89, 2.28f);
    float near = foreground(x, y, t, gust, 105, 126, 3.19f)
               + .68f * foreground(x, y, t, gust, 181, 178, 5.10f);
    float field = far * (1 - .83f * nearDepth) + middle * (1 - .36f * nearDepth);
    return __saturatef(near + field * (.77f + .48f * flurry));
}

} // namespace londonSnow
