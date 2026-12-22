#pragma once
#include <cmath>
#include <cuda_runtime.h>

// The painting is 29's last view. Its camera hangs one unit above the valley.
namespace aerial {
constexpr int width = 1024, height = 640;
constexpr float focal = 960 * 1.30f, tilt = .419f;

__host__ __device__ inline float3 operator+(float3 a, float3 b) { return {a.x+b.x, a.y+b.y, a.z+b.z}; }
__host__ __device__ inline float3 operator-(float3 a, float3 b) { return {a.x-b.x, a.y-b.y, a.z-b.z}; }
__host__ __device__ inline float3 operator*(float3 a, float k) { return {a.x*k, a.y*k, a.z*k}; }
__host__ __device__ inline float dot(float3 a, float3 b) { return a.x*b.x + a.y*b.y + a.z*b.z; }
__host__ __device__ inline float mix(float a, float b, float t) { return a + (b-a)*t; }
__host__ __device__ inline float3 mix(float3 a, float3 b, float t) { return a + (b-a)*t; }
__host__ __device__ inline float ramp(float a, float b, float x) {
    x = fminf(1, fmaxf(0, (x-a)/(b-a)));
    return x*x*x*(x*(6*x-15)+10);
}

struct Camera {
    float3 eye, right, up, ahead;

    // Yaw is positive to the right, pitch positive upwards.
    __host__ __device__ Camera(float3 at, float yaw, float pitch) : eye(at) {
        float s = sinf(yaw), c = cosf(yaw), u = sinf(pitch), v = cosf(pitch);
        right = {c, 0, -s};
        up = {-s*u, v, -c*u};
        ahead = {s*v, u, c*v};
    }
    __host__ __device__ float3 ray(float x, float y) const {
        return ahead + right*((x-width/2)/focal) + up*((height/2-y)/focal);
    }
    // Pixel position and distance along the view axis.
    __host__ __device__ float3 project(float3 p) const {
        p = p-eye;
        float z = dot(p,ahead);
        return {width/2 + focal*dot(p,right)/z, height/2 - focal*dot(p,up)/z, z};
    }
};

__host__ __device__ inline Camera painter() { return {{0,1,0}, 0, -tilt}; }

// Circle the bend in the road, turning left as the view lifts over the clouds.
inline Camera circle(float seconds) {
    float turn = .50f*ramp(0,7.6f,seconds) + .013f*fmaxf(0,seconds-3.8f);
    float lift = ramp(.5f,7,seconds);
    float3 pivot{0,0,2.25f};
    float radius = 2.25f + .60f*lift;
    float3 eye{pivot.x + radius*sinf(turn), 1 + .10f*lift, pivot.z - radius*cosf(turn)};
    return {eye, -turn - .05f*lift, -tilt + .245f*lift};
}
} // namespace aerial
