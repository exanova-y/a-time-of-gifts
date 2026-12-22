#pragma once
#include <algorithm>
#include <cmath>
#include <vector>

struct Pose {
    double x, y, vx, vy, size, phase, bank, glide, shine;
    double reach = 1;  // Length of the body after foreshortening.
};

namespace flight {
constexpr double pi = 3.141592653589793;
constexpr int fps = 24;
constexpr double length = 11.64;

// Piano attacks relative to 153.125 s in ambient.mp3. Each row has five
// counts of flapping, then five of banking, all in the performer's time.
constexpr double pulse[] = {
    0.000, 0.208, 0.395, 0.614, 0.800,  1.016, 1.198, 1.360, 1.574, 1.736,
    1.974, 2.142, 2.333, 2.518, 2.722,  2.896, 3.120, 3.318, 3.502, 3.712,
    3.914, 4.104, 4.264, 4.470, 4.668,  4.878, 5.068, 5.240, 5.434, 5.638,
    5.826, 6.016, 6.208, 6.404, 6.588,  6.808, 6.976, 7.166, 7.370, 7.548,
    7.772, 7.948, 8.138, 8.354, 8.522,  8.726, 8.928, 9.094, 9.286, 9.498,
    9.702, 9.910, 10.064, 10.260, 10.462,  10.682, 10.894, 11.056, 11.236, 11.420,
    length
};

struct Motion { double phase, glide, swing; };

inline double ease(double x) {
    x = std::clamp(x, 0., 1.);
    return x * x * (3 - 2 * x);
}

inline Motion motion(double t, bool halfRate = false) {
    auto next = std::upper_bound(pulse, pulse + 60, t);
    int i = std::max(0, int(next - pulse) - 1);
    double beat = i % 10 + (t - pulse[i]) / (pulse[i + 1] - pulse[i]);
    // Both tempos land on count five. Hold the next crest through the bank.
    double rate = halfRate ? .5 : 1.;
    double cycles = (4 * rate + 1) * (i / 10) + std::min(beat * rate, 4 * rate + .5)
                  + std::max(0., .5 - (10 - beat) * rate);
    double glide = ease((beat - 4.23) / .67) * ease((10 - beat) / .55);
    double arc = std::sin(pi * std::clamp((beat - 5) / 5, 0., 1.));
    return {pi * (1.5 + 2 * cycles), glide, arc * arc};
}

struct Path { double start, speed, height, scale, seed; };
struct Point { double x, y; };

constexpr Path arrivals[] = {
    {.21, 243, 53, 27, 4.2}, {.48, 226, -57, 21, 1.3}, {.87, 252, 139, 25, 2.3},
    {1.15, 213, -135, 17, 5.6}, {1.38, 228, 24, 30, .8}, {1.76, 241, -62, 20, 2.4},
    {2.11, 206, 105, 28, 1.8}, {2.25, 242, -152, 20, 3.4}, {2.68, 253, 41, 18, 4.7},
    {2.92, 227, -56, 25, 2.8}, {3.44, 235, 143, 19, 5.4}
};

// The seven returning flight paths from study 47, sampled with seed 19.
constexpr Path returning[] = {
    {4.565795, 258.776153, -105.122887, 17.651576, 4.232597},
    {4.837096, 250.195492, 11.718117, 24.457376, 5.300949},
    {5.030966, 255.790897, 119.681612, 27.644880, 3.695885},
    {5.315199, 261.795986, -111.389458, 20.303663, 3.126917},
    {5.545247, 258.926553, -12.727330, 29.720731, 6.219196},
    {5.805262, 249.059946, 119.737926, 19.506816, .237422},
    {6.013281, 269.035059, -100.379343, 29.484125, 5.052825}
};

inline double bell(double x) { return std::exp(-x * x); }

inline Point position(double t, Path b, bool entering) {
    double d = (t - b.start) * b.speed, s = b.seed;
    if (entering) {
        double x = d + 17 * sin(s + .006 * d) - 12 * sin(s);
        double y = 293 + .86 * b.height + 55 * cos(.0054 * d + s) - 63 * bell((d - 430) / 226);
        y += 21 * sin(.008 * d + s * .62) + 14 * sin(s * 3 + .003 * d);
        return {x, y};
    }
    double y = 292 + b.height - 67 * sin(d * .006 + b.start * .32);
    y += std::copysign(86., b.height) * bell((d - 490) / 185);
    y += 19 * sin(t * 2 + s) + 35 * sin(s + d * .005);
    return {1024 - d, y};
}

inline Pose cross(double t, Path b, bool entering, Motion m) {
    double h = entering ? .06 : .04;
    auto p = position(t, b, entering);
    auto a = position(t - h, b, entering), c = position(t + h, b, entering);
    double vx = (c.x - a.x) / (2 * h), vy = (c.y - a.y) / (2 * h);
    double s = b.seed, scale, bank, shine;
    if (entering) {
        scale = (30 + 1.73 * b.scale) * (.95 + .12 * sin(t * .94 + s));
        bank = .49 + .32 * cos(2.35 * t + s) + .24 * sin(s + t * 1.2);
        shine = .85 * bell((p.x - 738) / 172);
        vy *= .58;
        p.y += 2.6 * cos(m.phase) * (1 - m.glide) * (1 - m.glide);
    } else {
        scale = 30 + 1.73 * b.scale * (1 + .15 * sin(t + s));
        bank = .58 * sin(1.5 * t + s);
        shine = .85 * bell((p.x - 807) / 155);
        p.y = 294 + (p.y - 285) * .86;
    }
    bank += std::copysign(.31 * m.swing, sin(s));
    p.y -= 14 * m.swing;
    return {p.x, p.y, vx, vy, scale, m.phase, bank, m.glide, shine};
}

inline Point orbit(double u, int side) {
    double angle = 2.47 * u + side * pi;
    return {539 - 106 * u - 64 * u * u * u + 184 * cos(angle), 266 + 139 * sin(angle) - 15 * u};
}

inline Pose pair(double t, int side, Motion m) {
    double u = t - 8.4;
    auto a = orbit(u - .035, side), p = orbit(u, side), b = orbit(u + .035, side);
    double bank = .9 + .32 * cos(2 * u + side * pi) + (side ? -.28 : .28) * m.swing;
    double size = (120 + 26 * cos(u * 2.47 + side * pi)) * exp(-.105 * u * u);
    return {p.x, p.y + 45, (b.x-a.x)/.07, (b.y-a.y)/.07, size * 1.38,
            m.phase, bank, m.glide, .94 * exp(-.5 * u * u)};
}

inline std::vector<Pose> flock(double t, bool halfRate = false) {
    auto m = motion(t, halfRate);
    std::vector<Pose> birds;
    auto add = [&](Pose p, double margin) {
        if (p.x > -margin && p.x < 1024 + margin) birds.push_back(p);
    };
    for (auto path : arrivals) add(cross(t, path, true, m), 150);
    for (auto path : returning) add(cross(t, path, false, m), 150);
    for (int side : {0, 1}) add(pair(t, side, m), 230);
    std::sort(birds.begin(), birds.end(), [](Pose a, Pose b) { return a.size < b.size; });
    return birds;
}
} // namespace flight
