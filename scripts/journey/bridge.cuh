#pragma once
#include <cuda_runtime.h>

namespace bridge {
using Byte = unsigned char;
constexpr int width = 1080, height = 1157;

__device__ float unit(float a) { return fminf(1, fmaxf(0, a)); }
__device__ float ramp(float x, float lo, float hi) {
    float t = unit((x-lo)/(hi-lo));
    return t*t*(3-2*t);
}
__device__ float bell(float x) { return __expf(-x*x); }

__device__ float sample(const Byte* src, float2 p, int c) {
    float x = fminf(width-1.001f, fmaxf(0,p.x));
    float y = fminf(height-1.001f, fmaxf(0,p.y));
    float u = x-int(x), v = y-int(y);
    int k = (int(y)*width+int(x))*3+c;
    constexpr int row = width*3;
    return (1-v)*((1-u)*src[k]+u*src[k+3]) + v*((1-u)*src[k+row]+u*src[k+row+3]);
}

// Round the joins between depth planes without shifting either far edge.
__device__ float positive(float x, float radius) {
    if (fabsf(x)>=radius) return fmaxf(0,x);
    return (x+radius)*(x+radius)/(4*radius);
}

// Lamp posts at each depth stay rigid. The suspension cables span the
// gaps, while the rails follow a ground-plane homography about the horizon.
__device__ float perspective(float x, float y, float travel) {
    float d = fabsf(x-540);
    float near = 1-.38f*travel, mid = 1-.148f*travel, far = 1-.05f*travel;
    float outer = 219-46*ramp(y,672,824);
    float innerSlope = 52/(144/mid-92/far);
    float outerSlope = (266-outer)/(266/near-outer/mid);
    float shift = (innerSlope-far)*positive(d-92/far,18)
                + (mid-innerSlope)*positive(d-144/mid,18)
                + (outerSlope-mid)*positive(d-outer/mid,18)
                + (near-outerSlope)*positive(d-266/near,19);
    float scale = far+shift/fmaxf(d,1);
    float ground = 1/(1+.0059f*travel*fmaxf(0,y-920));
    return scale-positive(scale-ground,.024f*travel);
}

__device__ float rect(float2 p, float l, float r, float t, float b, float feather) {
    float edge = fminf(fminf(p.x-l,r-p.x), fminf(p.y-t,b-p.y));
    return ramp(edge,-feather,feather);
}

// The tram approaches the camera faster than the road. Its collector
// follows the wire, and its contact shadow covers the sleepers behind it.
__device__ float tram(float2 p) {
    float alpha = rect(p,414,531,834,978,3);
    alpha = fmaxf(alpha,rect(p,424,525,832,842,3));
    alpha = fmaxf(alpha,rect(p,435,499,826,841,2));
    alpha = fmaxf(alpha,rect(p,449,496,819,836,2));
    alpha = fmaxf(alpha,rect(p,399,416,864,888,3));
    alpha = fmaxf(alpha,rect(p,528,534,857,890,3));
    alpha = fmaxf(alpha,rect(p,421,526,973,987,5));
    return fmaxf(alpha,rect(p,410,537,971,991,11));
}

__device__ float hash(int x, int y) {
    unsigned k = unsigned(x)*2654435761u+unsigned(y)*2246822519u;
    k = (k^(k>>16))*3266489917u;
    return ((k^(k>>15))&65535)/65535.f;
}

__device__ float cloud(float x, float y) {
    int i = __float2int_rd(x), j = __float2int_rd(y);
    float u = ramp(x-i,0,1), v = ramp(y-j,0,1);
    return (1-v)*((1-u)*hash(i,j)+u*hash(i+1,j))+
           v*((1-u)*hash(i,j+1)+u*hash(i+1,j+1));
}

__device__ float mist(float2 p, float t, float travel) {
    float x = p.x*.006f-.21f*t, y = p.y*.012f+.15f*t;
    float vapor = cloud(x,y)+.45f*cloud(2.1f*x,2.3f*y-t*.18f);
    float bank = bell((p.y-857+170*travel+55*vapor)/114);
    return (.064f+.27f*bank*vapor)*(1-.83f*travel);
}

__device__ float reflection(float2 p, float t, float progress) {
    float dy = p.y-1000;
    float rail = 503-.45f*dy-.0023f*dy*dy;
    float hot = bell((p.x-rail)/3.7f)+.42f*bell((p.x-rail)/13);
    float wet = .42f*bell((p.x-460+.29f*dy)/26);
    float glint = .52f+.48f*bell((dy-87+66*progress)/27);
    return (hot+wet)*glint*ramp(dy,-7,8)*(.93f+.07f*sinf(t*5));
}

__global__ void cross(const Byte* src, Byte* out, float t, float progress) {
    int x = blockIdx.x*16+threadIdx.x, y = blockIdx.y*16+threadIdx.y;
    float u = (x+.5f)*1.05f+2.4f, v = (y+.5f)*1.05f+470;
    float travel = progress*(1.18f-.18f*progress);
    float scale = perspective(u,v,travel);
    float2 scene = make_float2(540+(u-540)*scale,920+(v-920)*scale);
    float inv = 1-.365f*progress;
    float2 car = make_float2(532+(u-532)*inv,920+(v-920)*inv);
    float pole = rect(car,428,535,698,851,28)*ramp(car.y,665,735);
    float opacity = fmaxf(pole,tram(car));
    float fog = mist(scene,t,travel)*(1-.62f*opacity);
    float halo = bell((car.x-466)/58)*bell((car.y-944)/45);
    float light = 54*reflection(scene,t,progress)*(1-opacity)+halo*(16+20*progress);
    for (int c=0; c<3; ++c) {
        float value = (1-opacity)*sample(src,scene,c)+opacity*sample(src,car,c);
        value += fog*((c==0?202.f:c==1?177.f:171.f)-value);
        value += light*(c==0?.16f:c==1?.72f:1.f);
        out[(y*1024+x)*3+c] = (Byte)fminf(255,value);
    }
}

inline void draw(const Byte* src, Byte* out, float seconds, float progress) {
    cross<<<dim3(64,40),dim3(16,16)>>>(src,out,seconds,progress);
}
} // namespace bridge
