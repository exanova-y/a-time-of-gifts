#pragma once
#include "device.cuh"
#include "flight.hpp"
#include <cufft.h>
#include <array>
#include "../gpu/flow.cu"

namespace air {
constexpr int pixels = 320 * 512, frequencies = 320 * 257;

inline void fftCheck(cufftResult status) {
    if (status != CUFFT_SUCCESS)
        throw std::runtime_error("cuFFT error " + std::to_string(int(status)));
}

struct Plan {
    cufftHandle handle;
    explicit Plan(cufftType type) {
        int shape[] = {320, 512};
        fftCheck(cufftPlanMany(&handle, 2, shape, nullptr, 1, 0, nullptr, 1, 0, type, 2));
    }
    ~Plan() { cufftDestroy(handle); }
};

// Remove the longitudinal velocity component, then normalize the inverse FFT.
__global__ void project(cufftComplex* field) {
    int i = blockIdx.x * blockDim.x + threadIdx.x;
    if (i >= frequencies) return;
    int row = i / 257;
    float x = (i % 257) / 512.f, y = (row < 160 ? row : row - 320) / 320.f;
    float inv = 1.f / fmaxf(1.e-12f, x*x + y*y);
    float2 a = field[i], b = field[i + frequencies];
    float real = (x * a.x + y * b.x) * inv;
    float imag = (x * a.y + y * b.y) * inv;
    field[i] = {(a.x - x * real) / pixels, (a.y - x * imag) / pixels};
    field[i + frequencies] = {(b.x - y * real) / pixels, (b.y - y * imag) / pixels};
}

struct Wind {
    Device<float> field{6 * pixels};
    Device<cufftComplex> spectrum{2 * frequencies};
    Device<float> impulses{6 * 20};
    Plan forward{CUFFT_R2C}, inverse{CUFFT_C2R};
    float* prev = field.data();
    float* next = prev + 3 * pixels;

    Wind() { check(cudaMemset(prev, 0, 3 * pixels * sizeof(float))); }

    float* step(const std::vector<Pose>& birds, double seconds) {
        std::array<float, 6 * 20> force;
        if (birds.size() > force.size() / 6) throw std::runtime_error("Too many birds");
        int i = 0;
        for (auto p : birds) {
            force[i++] = p.x * .5;
            force[i++] = p.y * .5;
            force[i++] = p.vx;
            force[i++] = p.vy;
            force[i++] = 1 / std::clamp(p.size * .139, 3., 17.);
            force[i++] = sin(p.phase) * (1 - p.glide);
        }
        check(cudaMemcpy(impulses.data(), force.data(), i * sizeof(float), cudaMemcpyHostToDevice));
        flow<<<dim3(32, 20), dim3(16, 16)>>>(prev, next, impulses.data(), birds.size(), seconds);
        check(cudaGetLastError());
        fftCheck(cufftExecR2C(forward.handle, next, spectrum.data()));
        project<<<(frequencies + 255) / 256, 256>>>(spectrum.data());
        check(cudaGetLastError());
        fftCheck(cufftExecC2R(inverse.handle, spectrum.data(), next));
        std::swap(prev, next);
        return prev;
    }
};
} // namespace air
