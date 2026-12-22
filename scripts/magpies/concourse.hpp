#pragma once

#include <algorithm>
#include <cmath>
#include <stdexcept>
#include <vector>

namespace concourse {

constexpr int width = 736, height = 981, pixels = width * height;
using Plane = std::vector<float>;

template <class Pixel>
inline Plane plane(Pixel value) {
    Plane out(pixels);
    for (int y = 0; y < height; ++y)
        for (int x = 0; x < width; ++x)
            out[y * width + x] = value(x, y);
    return out;
}

inline float ramp(float t, float limit = 1) {
    return std::clamp(t, 0.f, limit);
}

inline float mix(float a, float b, float weight) {
    return a + (b - a) * weight;
}

inline float bell(float x, float y = 0) {
    return std::exp(-x * x - y * y);
}

inline float fold(float x, float start, float span) {
    float offset = x - start + span;
    float period = 2 * span;
    return start + std::abs(offset - std::floor(offset / period) * period - span);
}

// Match the original remap's 1/32-pixel interpolation grid.
inline float sample(const Plane& src, int origin, float distance, int stride = 1) {
    int fixed = static_cast<int>(std::nearbyint(distance * 32));
    int first = origin + (fixed / 32) * stride;
    return mix(src[first], src[first + stride], (fixed % 32) / 32.f);
}

inline int reflect(int i, int size) {
    return i < 0 ? -i : (i >= size ? 2 * size - 2 - i : i);
}

inline Plane horizontalMean(const Plane& src, int radius) {
    Plane out(pixels);
    for (int row = 0; row < pixels; row += width) {
        double sum = 0;
        for (int x = -radius; x < radius; ++x)
            sum += src[row + reflect(x, width)];
        for (int x = 0; x < width; ++x) {
            sum += src[row + reflect(x + radius, width)];
            out[row + x] = static_cast<float>(sum / (2 * radius + 1));
            sum -= src[row + reflect(x - radius, width)];
        }
    }
    return out;
}

inline Plane gaussian(const Plane& src, int sigma) {
    int radius = 4 * sigma;
    std::vector<double> kernel(radius + 1);
    double sum = 0;
    for (int d = 0; d <= radius; ++d) {
        kernel[d] = std::exp(-0.5 * d * d / (sigma * sigma));
        sum += (d ? 2 : 1) * kernel[d];
    }
    Plane tmp(pixels), out(pixels);
    for (int y = 0; y < height; ++y) {
        int row = y * width;
        for (int d = -radius; d <= radius; ++d) {
            float weight = static_cast<float>(kernel[std::abs(d)] / sum);
            for (int x = 0; x < width; ++x)
                tmp[row + x] += weight * src[row + reflect(x + d, width)];
        }
    }
    for (int y = 0; y < height; ++y) {
        for (int d = -radius; d <= radius; ++d) {
            float weight = static_cast<float>(kernel[std::abs(d)] / sum);
            int row = reflect(y + d, height) * width;
            for (int x = 0; x < width; ++x)
                out[y * width + x] += weight * tmp[row + x];
        }
    }
    return out;
}

inline bool central(int x, int y) {
    bool wall = x >= 68 && x < 421 && y > 334;
    wall &= y > 378 || x < 110 || x > 220;
    wall &= x < 390 || y > 426;
    return wall || (x > 406 && x < 570 && y > 429 && y < 719)
        || (x > 99 && x < 543 + 0.61f * (y - 715) && y >= 712);
}

inline Plane wallStrip(const Plane& src) {
    // Continue the horizontal seams without repeating the smaller flare.
    return plane([&](int x, int y) {
        int column = static_cast<int>(fold(x, 411, 45));
        float wall = src[std::max(y, 424) * width + column];
        float row = std::min(354.f, 318 + 0.48f * (y - 318));
        float transom = x >= 68 && x < 112
            ? src[332 * width + x]
            : sample(src, std::min(290, x), row, width);
        return mix(wall, transom, ramp((438 - y) / 81.f));
    });
}

inline Plane wall(const Plane& src, int channel) {
    constexpr int glow[] = {6, 13, 25}, tint[] = {27, 45, 53}, beam[] = {17, 31, 44};
    Plane strip = wallStrip(src);
    Plane blurred = horizontalMean(strip, 37);
    return plane([&](int x, int y) {
        int i = y * width + x;
        float value = mix(strip[i], blurred[i], ramp((y - 562) / 40.f, 0.83f));
        value *= 1 - ramp((300 - x) * 0.0023f, 0.58f) * ramp((y - 337) / 44.f);
        value += glow[channel] * bell((x - 290) / 120.f, (y - 570) / 155.f);
        // Restore the broad reflection for the travelling halo pass.
        float a = 0.879f * (x - 393) + 0.477f * (y - 457);
        float b = 0.956f * (0.879f * (y - 457) - 0.477f * (x - 393));
        float ring = std::hypot(a, b) - 269;
        value += tint[channel] * (bell((ring - (channel - 1) * 6) / 11)
            + 0.42f * bell(ring / 24));
        float shaft = bell((x - 630 + 0.9f * (y - 540)) / 81, (y - 640) / 74.f);
        return value + shaft * ramp((577 - x) / 52.f) * beam[channel];
    });
}

inline Plane paving(const Plane& src, int channel) {
    constexpr int shadow[] = {19, 22, 28};
    // Reuse the grit between the two shadows but project a single set of joints.
    Plane tile = plane([&](int x, int y) {
        float start = std::max(355.f, 380 - (y - 715) * 0.18f);
        float span = std::max(15.f, std::max(y - 447, 230) * 0.23f - 42);
        return sample(src, y * width, fold(x, start, span));
    });
    Plane blur = gaussian(tile, 3);
    Plane mid = horizontalMean(tile, 76);
    return plane([&](int x, int y) {
        int i = y * width + x;
        float dist = std::max(y - 447, 230);
        float shade = ramp(0.92f * bell((x - 415) / (dist * 0.37f))
            + 0.25f * bell((x - 475) / 135.f));
        float value = (mid[i] + (tile[i] - blur[i])) * shade + (1 - shade) * shadow[channel];
        float line = std::remainder(x - (346 + 0.013f * dist), dist * 0.23f);
        return value * (1 - 0.58f * bell(line / 1.2f) * ramp((y - 710) / 100.f));
    });
}

inline void restore(Plane& plate, int channel, const Plane& mask, const Plane& distant) {
    Plane backdrop = wall(plate, channel);
    Plane ground = paving(plate, channel);
    for (int i = 0; i < pixels; ++i) {
        float fill = mix(backdrop[i], ground[i], ramp((i / width - 690) / 36.f));
        plate[i] = mix(plate[i], fill, mask[i]);
    }
    // Continue the sunlit opening between columns behind the distant group.
    Plane opening = gaussian(plane([&](int x, int y) {
        return sample(plate, y * width, 654 + (x - 655) * 0.09f);
    }), 2);
    for (int i = 0; i < pixels; ++i) {
        float shade = 1 - ramp((i % width - 655) * 0.003f, 0.3f);
        plate[i] = mix(plate[i], opening[i] * shade, distant[i]);
    }
}

}  // namespace concourse

inline void cleanStation(std::vector<unsigned char>& bgr) {
    using namespace concourse;
    if (bgr.size() != 3 * pixels)
        throw std::invalid_argument("Expected a 736 x 981 BGR station image");
    Plane mask = gaussian(plane(central), 4);
    Plane distant = gaussian(plane([](int x, int y) {
        return x > 663 && y > 441 && y < 615;
    }), 5);
    for (int channel = 0; channel < 3; ++channel) {
        Plane plate(pixels);
        for (int i = 0; i < pixels; ++i)
            plate[i] = bgr[3 * i + channel];
        restore(plate, channel, mask, distant);
        for (int i = 0; i < pixels; ++i)
            bgr[3 * i + channel] = static_cast<unsigned char>(std::clamp(plate[i], 0.f, 255.f));
    }
}
