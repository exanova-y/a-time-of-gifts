#pragma once
#include <algorithm>
#include <cuda_runtime.h>
#include <random>
#include <vector>
#include "../magpies/device.cuh"

namespace paint {
struct Stroke {
    float x, y, ca, sa, length, width, bend, time;
};

constexpr int count = 196;
__constant__ Stroke brushes[count];

inline void load(int cut) {
    std::mt19937 engine(4010 + cut);
    auto unit = [&]() { return std::generate_canonical<float, 24>(engine); };
    Stroke paths[count];
    for (auto& s : paths) {
        float a = unit()*6.283185f, len = 92 + 179*unit();
        s = {unit()*1024, unit()*640, cosf(a), sinf(a), len, len*(.22f+.14f*unit()),
             1.55f*unit()-.78f, unit()};
    }
    check(cudaMemcpyToSymbol(brushes, paths, sizeof(paths)));
}

__device__ float smooth(float p) {
    p = __saturatef(p);
    return p*p*(3-2*p);
}

// The earliest curved stroke at each pixel sets the order of the reveal.
// Precompute once to keep the texture stationary between frames.
__global__ void schedule(float* mask) {
    int x = blockIdx.x*16 + threadIdx.x, y = blockIdx.y*16 + threadIdx.y;
    float time = 1;
    for (int i = 0; i < count; ++i) {
        const auto& b = brushes[i];
        float u = ((x-b.x)*b.ca + (y-b.y)*b.sa)/b.length;
        float v = ((y-b.y)*b.ca - (x-b.x)*b.sa)/b.width + b.bend*u*u;
        float edge = u*u*u*u + v*v;
        if (edge > 4.f) continue;
        float drag = .44f*sinf(42*v+i)+.35f*sinf(81*v-.3f*i)+.21f*sinf(135*v+i);
        float contact = b.time + .12f*u + .06f*v*v + .02f*drag;
        time = fminf(time, contact + .43f*fmaxf(0,edge-.38f+.105f*drag));
    }
    mask[y*1024+x] = time;
}

// Feather the stroke boundaries while retaining fine bristle marks.
template<bool across>
__global__ void diffuse(const float* src, float* dst) {
    int x = blockIdx.x*16 + threadIdx.x, y = blockIdx.y*16 + threadIdx.y;
    float sum = 0, weight = 0;
    for (int d=-14; d<=14; ++d) {
        int u = across ? min(1023,max(0,x+d)) : x;
        int v = across ? y : min(639,max(0,y+d));
        float w = __expf(-d*d/55.f);
        sum += w*src[v*1024+u];
        weight += w;
    }
    int i = y*1024+x;
    dst[i] = .85f*sum/weight + .15f*src[i];
}

__global__ void dissolve(const unsigned char* a, const unsigned char* b,
                         const float* mask, unsigned char* out, float progress) {
    int x = blockIdx.x*16 + threadIdx.x, y = blockIdx.y*16 + threadIdx.y;
    int i = y*1024+x;
    float p = .45f*progress + .55f*smooth(progress);
    float arrival = .25f + .5f*mask[i];
    float mix = .7f*smooth(.5f + (p-arrival)/.50f) + .3f*smooth(p);
    for (int c=3*i; c<3*i+3; ++c)
        out[c] = a[c] + mix*(b[c]-a[c]) + .5f;
}

struct Wash {
    int previous = -1;
    Device<float> order{1024 * 640}, scratch{1024 * 640};
    void apply(int cut, const unsigned char* a, const unsigned char* b, unsigned char* out, float p) {
        dim3 grid(64,40), block(16,16);
        if (cut != previous) {
            load(cut);
            schedule<<<grid,block>>>(order.data());
            check(cudaGetLastError());
            std::vector<float> rank(1024*640);
            check(cudaMemcpy(rank.data(),order.data(),rank.size()*sizeof(float),cudaMemcpyDeviceToHost));
            normalize(rank);
            check(cudaMemcpy(order.data(),rank.data(),rank.size()*sizeof(float),cudaMemcpyHostToDevice));
            diffuse<true><<<grid,block>>>(order.data(),scratch.data());
            diffuse<false><<<grid,block>>>(scratch.data(),order.data());
            previous = cut;
        }
        dissolve<<<grid,block>>>(a,b,order.data(),out,p);
    }

    // Rank rather than scale the paint times so half the picture changes on the downbeat.
    static void normalize(std::vector<float>& field) {
        auto bin = [](float t) { return std::clamp(int((t+.2f)*3200),0,4095); };
        int cumulative[4096] = {};
        for (float t : field) ++cumulative[bin(t)];
        int sum = 0;
        for (int& n : cumulative) {
            sum += n;
            n = sum - n/2;
        }
        for (float& t : field) t = float(cumulative[bin(t)]) / field.size();
    }
};
} // namespace paint
