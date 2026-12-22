#pragma once

#include "device.cuh"
#include "feathers.hpp"

namespace plumage {
constexpr int width = 2048, height = 1280;
constexpr int pixels = width * height;

// Thin shafts get a half-sample outline before the aperture blur, as in
// the old filled vector paths. Use even-odd winding for folded vanes.
__device__ bool covered(const Polygon& patch, float x, float y) {
    bool inside = false;
    float2 a = patch.points[patch.count-1];
    for (int i = 0; i < patch.count; ++i) {
        float2 b = patch.points[i];
        float dx = b.x-a.x, dy = b.y-a.y;
        float u = x-a.x, v = y-a.y;
        float cross = dx*v-dy*u;
        if ((a.y > y) != (b.y > y) && (cross > 0) == (dy > 0))
            inside = !inside;
        float len2 = dx*dx+dy*dy, along = dx*u+dy*v;
        if (along >= 0 && along <= len2 && len2 > 0 && cross*cross <= .36f*len2)
            return true;
        a = b;
    }
    return inside;
}

// Each polygon can finish in any order. The last painted layer wins.
__global__ void fill(const Polygon* shapes, unsigned* order) {
    const Polygon& patch = shapes[blockIdx.x];
    float2 lo = patch.points[0], hi = lo;
    for (int i = 1; i < patch.count; ++i) {
        float2 p = patch.points[i];
        lo.x = fminf(lo.x,p.x); lo.y = fminf(lo.y,p.y);
        hi.x = fmaxf(hi.x,p.x); hi.y = fmaxf(hi.y,p.y);
    }
    int left = max(0,__float2int_rd(lo.x)), top = max(0,__float2int_rd(lo.y));
    int right = min(width-1,__float2int_ru(hi.x)), bottom = min(height-1,__float2int_ru(hi.y));
    if (left > right || top > bottom) return;
    int w = right-left+1;
    for (int j = threadIdx.x; j < w*(bottom-top+1); j += blockDim.x) {
        int x = left+j%w, y = top+j/w;
        if (covered(patch,x,y)) atomicMax(order+y*width+x,blockIdx.x+1);
    }
}

template<bool horizontal>
__global__ void blur(const Polygon* shapes, const unsigned* order,
                     const uchar4* row, uchar4* out) {
    int x = blockIdx.x*blockDim.x+threadIdx.x, y = blockIdx.y*blockDim.y+threadIdx.y;
    float4 c = {};
    // Separable five-tap Gaussian at sigma 1.05 supersamples.
    #pragma unroll
    for (int i = -2; i <= 2; ++i) {
        float w = i == 0 ? .38509462f : abs(i) == 1 ? .24468565f : .06276704f;
        int p = horizontal ? y*width+min(width-1,max(0,x+i)) : min(height-1,max(0,y+i))*width+x;
        uchar4 v;
        if (horizontal) {
            unsigned id = order[p];
            if (!id) continue;
            v = shapes[id-1].color;
        } else {
            v = row[p];
        }
        c.x += w*v.x; c.y += w*v.y; c.z += w*v.z; c.w += w*v.w;
    }
    out[y*width+x] = make_uchar4(c.x+.5f,c.y+.5f,c.z+.5f,c.w+.5f);
}
} // namespace plumage

struct Plumage {
    static constexpr size_t capacity = 8192;
    std::vector<plumage::Polygon> shapes;
    Device<plumage::Polygon> polygons{capacity};
    Device<unsigned> order{plumage::pixels};
    Device<uchar4> rows{plumage::pixels};

    void draw(const std::vector<Pose>& birds, uchar4* sheet) {
        shapes.clear();
        for (const auto& pose : birds) plumage::Bird(pose, shapes).draw();
        if (shapes.size() > capacity) throw std::runtime_error("Too many plumage layers");
        check(cudaMemset(order.data(), 0, plumage::pixels*sizeof(unsigned)));
        if (!shapes.empty()) {
            check(cudaMemcpy(polygons.data(), shapes.data(), shapes.size()*sizeof(plumage::Polygon),
                             cudaMemcpyHostToDevice));
            plumage::fill<<<shapes.size(),128>>>(polygons.data(), order.data());
        }
        dim3 grid(plumage::width/32, plumage::height/8), block(32,8);
        plumage::blur<true><<<grid,block>>>(polygons.data(), order.data(), nullptr, rows.data());
        plumage::blur<false><<<grid,block>>>(nullptr, nullptr, rows.data(), sheet);
        check(cudaGetLastError());
    }
};
