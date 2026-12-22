#pragma once
#include "device.cuh"
#include "gait.hpp"
#include <array>
#include <vector>

namespace commuters {
#include "../gpu/platform.cu"

constexpr int sides = 16;
constexpr int bytes = 1024 * 640 * 3;
constexpr int pixels = 2048 * 1280;

struct Mesh {
    struct Sample { double u, v, fold; };
    std::array<Sample, sides> circle;
    std::vector<float4> vertices;
    std::vector<int> strips;

    Mesh() {
        for (int i = 0; i < sides; ++i) {
            double angle = i * (2 * Gait::pi / sides);
            circle[i] = {cos(angle), sin(angle), 3 * sin(5 * angle)};
        }
    }

    void build(double t) {
        vertices.clear();
        strips.clear();
        for (auto w : traffic) {
            w.x += t * w.vx;
            w.z += t * w.vz;
            if (fabs(w.x) > w.z * .46 + .55 || w.z < 1) continue;
            double speed = hypot(w.vx, w.vz), scale = w.height / 1.748;
            double dx = w.vx / speed, dz = w.vz / speed;
            Gait gait{fmod(t / w.period + w.start, 1.), speed * w.period / scale, w.coat};
            gait.pose([&](int tone, std::initializer_list<Ring> rings) {
                int start = vertices.size() / sides;
                for (int i = 1; i < int(rings.size()); ++i) strips.push_back(start + i - 1);
                for (auto ring : rings) {
                    for (auto [u, v, fold] : circle) {
                        double a = scale * (ring.side + ring.width * u);
                        double b = scale * (ring.forward + ring.depth * v);
                        vertices.push_back(make_float4(w.x + a * dz + b * dx, scale * ring.height,
                                                       w.z - a * dx + b * dz,
                                                       tone + 8 * (u * dz + v * dx) + fold));
                    }
                }
            });
        }
    }
};

__global__ void average(const unsigned char* samples, unsigned char* base) {
    int i = blockIdx.x * blockDim.x + threadIdx.x;
    if (i < bytes) base[i] = (samples[i] + samples[i + bytes] + samples[i + 2 * bytes]) / 3;
}

struct Platform {
    static constexpr int capacity = 80 * std::size(traffic);
    Device<float4> vertices{capacity * sides};
    Device<int> strips{capacity};
    Device<unsigned> depth{pixels}, shadow{pixels};
    Device<unsigned char> samples{3 * bytes};
    Mesh mesh;

    void expose(double t, float top, const unsigned char* photo, unsigned char* dst, unsigned char* plate) {
        mesh.build(t);
        if (mesh.vertices.size() > capacity * sides)
            throw std::runtime_error("Passenger mesh exceeded station capacity");
        check(cudaMemset(depth.data(), 0, pixels * sizeof(unsigned)));
        check(cudaMemset(shadow.data(), 0, pixels * sizeof(unsigned)));
        if (!mesh.strips.empty()) {
            check(cudaMemcpy(vertices.data(), mesh.vertices.data(), mesh.vertices.size() * sizeof(float4),
                             cudaMemcpyHostToDevice));
            check(cudaMemcpy(strips.data(), mesh.strips.data(), mesh.strips.size() * sizeof(int),
                             cudaMemcpyHostToDevice));
            raster<<<dim3(mesh.strips.size(), sides, 2), 64>>>(
                vertices.data(), strips.data(), depth.data(), shadow.data(), top);
            check(cudaGetLastError());
        }
        develop<<<dim3(64, 40), dim3(16, 16)>>>(photo, dst, plate, depth.data(), shadow.data(), top);
        check(cudaGetLastError());
    }

    float draw(double seconds, const unsigned char* photo, unsigned char* base,
               unsigned char* plate, bool locked) {
        // Ease the view down to show complete strides as the pair reach the hall.
        double tilt = locked ? 0. : sin(std::min(seconds / 14, .5) * Gait::pi);
        float top = 56 + 190 * tilt * tilt;
        for (int i = 0; i < 3; ++i)
            expose(seconds + (i - 1) / 144., top, photo, samples.data() + i * bytes, plate);
        average<<<(bytes + 255) / 256, 256>>>(samples.data(), base);
        check(cudaGetLastError());
        return top;
    }
};
} // namespace commuters

using Station = commuters::Platform;
