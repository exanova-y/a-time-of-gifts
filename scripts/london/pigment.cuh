#pragma once
#include "../journey/water.cuh"

namespace pigment {
using Byte = unsigned char;
using water::random01;

__device__ float3 clean(const Byte* plate, int x, int y) {
    int i = water::offset(x,y);
    float3 result;
    float* channels = &result.x;
    for (int c=0; c<3; ++c) {
        float base = plate[i+c];
        float fine = water::thaw(plate+c,x,y,3,base);
        channels[c] = water::thaw(plate+c,x,y,6,fine);
    }
    return result;
}

// Each dab follows a local edge. Raised ridges run along its long axis,
// so changing the light never requires changing the stroke layout.
__device__ void stroke(float3& color, const Byte* plate, const float4* ground,
                       int x, int y, int spacing, int col, int row) {
    unsigned seed = col*65183u + row*18713u + spacing*33223u;
    int u = min(1023,max(0,int((col+random01(seed))*spacing)));
    int v = min(639,max(0,int((row+random01(seed+1))*spacing)));
    float4 g = ground[v*1024+u];
    float angle = g.y + .58f*(random01(seed+2)-.5f);
    float r = spacing*(.88f+.38f*g.x);
    float s = ((x-u)*cosf(angle)+(y-v)*sinf(angle))/(2.2f*r);
    float a = ((y-v)*cosf(angle)-(x-u)*sinf(angle))/(.67f*r);
    a += s*s*(random01(seed+3)-.5f);
    float edge = 1 - s*s*s*s - a*a;
    if (edge < -.12f) return;
    float hair = sinf(a*17+seed%13) + .6f*sinf(a*43);
    float alpha = __saturatef(4*edge+.34f*hair) * (.62f+.08f*hair);
    float3 load = clean(plate,u,v);
    float glint = 3.2f*hair + 11*water::bell((a+.65f)*7) - 4*a;
    float warmth = 10*(random01(seed+4)-.5f);
    color.x += alpha*(load.x+glint-warmth-color.x);
    color.y += alpha*(load.y+glint-color.y);
    color.z += alpha*(load.z+glint+warmth-color.z);
}

__global__ void paint(const Byte* plate, const float4* ground, Byte* oil) {
    int x = blockIdx.x*16+threadIdx.x, y = blockIdx.y*16+threadIdx.y;
    int i = y*1024+x;
    float3 original = clean(plate,x,y), color = original;
    for (int spacing=10; spacing>=5; spacing/=2) {
        for (int j=-2; j<=2; ++j) for (int k=-2; k<=2; ++k)
            stroke(color,plate,ground,x,y,spacing,x/spacing+k,y/spacing+j);
    }
    float fine = __saturatef(ground[i].z/145.f);
    float amber = __saturatef((original.z-original.x)/66);
    float weight = .78f-.46f*fmaxf(fine,amber);
    for (int c=0; c<3; ++c) {
        float value = water::mix((&original.x)[c], (&color.x)[c], weight);
        oil[i*3+c] = __float2uint_rn(fminf(255,fmaxf(0,value)));
    }
}
} // namespace pigment
