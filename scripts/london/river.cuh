#pragma once
#include "height.cuh"

namespace stream {
using water::bell;
using water::mix;
using water::noise;
using water::ramp;
using water::random01;
using Byte = unsigned char;

// In the 1024 x 640 crop the walkway meets the sloping wall below the
// lamps. Trace the bridge and mooring separately from the near bank.
__device__ float edge(float x, float y) {
    float path = x - (236.f + .141f*(y-425));
    float wall = y - (425.f - .47f*(x-236));
    float quay = 348 + .045f*fmaxf(0,x-714) + 6*ramp(863,877,x);
    return fminf(fminf(path,wall),y-quay);
}

// Remove the old pigment before any brush can load it, even when the
// brush centre lies on the bank. Keep depth for the snow and camera.
__global__ void clear(Byte* plate, float4* surface) {
    int x = blockIdx.x*16+threadIdx.x, y = blockIdx.y*16+threadIdx.y;
    if (edge(x,y)<-1) return;
    int i = y*1024+x;
    surface[i] = make_float4(surface[i].x,0,0,0);
    float haze = bell((y-342)/49);
    float value = mix(78,180-60*ramp(570,965,x),haze);
    plate[3*i] = value+3;
    plate[3*i+1] = value;
    plate[3*i+2] = value+2;
}

struct Mirror {
    float x, y, pitch, tilt, relief;
};

__device__ Mirror reflect(float x, float y, float t, float gust) {
    auto s = thames::intersect(x,y,t,gust);
    float pitch = (y-thames::horizon)/thames::focal;
    float dot = (pitch+s.dz+s.dx*(x-512)/thames::focal)/(1+s.dx*s.dx+s.dz*s.dz);
    float u = x-2*thames::focal*dot*s.dx;
    float v = y+(y-thames::horizon)*s.height/(thames::eye-s.height);
    float bend = 5*noise(.024f*x+t*.35f,.056f*v-t*.65f);
    float ripple = noise(x*.072f+t*.7f, (v+bend)*.32f-t*2.35f)-.5f;
    float fine = noise(x*.142f-t*.68f,(v-bend)*.48f-t*1.74f)-.5f;
    float relief = 1.65f*ripple+fine;
    float tilt = 2*dot-pitch+.088f*relief;
    return {u+24*relief,fminf(311,338-650*tilt),pitch,tilt,relief};
}

// Project only the painted skyline into the river. A soft footprint
// approximates the spread of rays reflected by neighbouring facets.
__device__ float backdrop(const Byte* paint, Mirror r) {
    float x = r.x, y = r.y;
    return .40f*water::sample(paint,x,y)
         + .20f*water::sample(paint,x+7,y-9)
         + .20f*water::sample(paint,x-6,y+10)
         + .20f*water::sample(paint,x-2,y-18);
}

__device__ float lamps(float y, Mirror r) {
    float d = y-348;
    float warm = bell((r.x-382+.52f*d)/(26+.18f*d))*ramp(620,464,y);
    float chain = bell((r.x-348+.62f*d)/(16+.14f*d))*ramp(590,441,y);
    float clock = bell((r.x-595)/(9+.095f*d));
    float quay = bell((r.x-777)/(6+.16f*d)) + .74f*bell((r.x-942)/(13+.09f*d));
    float sheen = bell((r.tilt-.18f)/.106f);
    float glint = bell((r.tilt-.158f)/.043f);
    float west = (warm+.62f*chain)*(.11f+.79f*sheen+.82f*glint);
    float east = clock*(.4f+bell((r.tilt-.19f)/.09f)) + .84f*quay*bell((r.tilt-.08f)/.062f);
    return (west+.73f*east)*(.91f+.32f*r.relief)*ramp(-.035f,.056f,r.tilt);
}

__device__ float4 shade(const Byte* oil, float x, float y, Mirror r) {
    float near = ramp(346,659,y);
    float facing = tanhf((r.tilt-r.pitch)*6);
    float reflection = (.39f-.15f*near)*ramp(-.10f,.17f,r.tilt);
    float shadow = 1-.51f*bell((x-251)/70)-.28f*bell((x-1000)/134);
    float diffuse = 91-56*near + (9+20*near)*facing + 9*r.relief;
    float edgeShade = 1-.41f*bell(edge(x,y)/11);
    float base = shadow*diffuse;
    // Distant ripples lose contrast into the same haze as the bridge.
    float mist = .94f*bell((y-343)/77);
    float far = 184-38*ramp(580,920,x)-30*bell((x-288)/86);
    float gold = lamps(y,r)*(1-.72f*mist);
    float value = mix(base,far,mist)*mix(edgeShade,1,mist);
    reflection *= (1-mist)*edgeShade;
    return make_float4(value+reflection*backdrop(oil,r)-15*gold,
                       value+reflection*backdrop(oil+1,r),
                       value+reflection*backdrop(oil+2,r)+5*gold,gold);
}

__global__ void light(const Byte* oil, float4* river, float t, float wind) {
    int x = blockIdx.x*16+threadIdx.x, y = blockIdx.y*16+threadIdx.y;
    if (y<330) return;
    auto ray = reflect(x,y,t,wind);
    river[y*1024+x] = shade(oil,x,y,ray);
}

// Lay short strokes of reflected colour across the moving wave field.
// The marks stay on one canvas while changing light reloads each brush.
__device__ float4 strokes(const float4* river, float x, float y) {
    float4 paint = river[__float2int_rn(y)*1024+__float2int_rn(x)];
    int row = int(y/4), col = int(x/10);
    for (int j=-1; j<=1; ++j) for (int k=-1; k<=1; ++k) {
        unsigned key = (row+j)*9211u+(col+k)*509u;
        int u = min(1023,max(0,int((col+k+random01(key))*10)));
        int v = min(639,int((row+j+random01(key+1))*4));
        float s = (x-u)*.082f;
        float a = (y-v+(random01(key+2)-.5f)*s*4+s*s)*.35f;
        float hairs = sinf(a*17+key%17)+.42f*sinf(a*37);
        float alpha = .35f*__saturatef(3*(1-s*s*s*s-a*a)+.43f*hairs);
        float4 dab = river[v*1024+u];
        float ridge = 5.2f*hairs-6*a;
        paint.x = mix(paint.x,dab.x+ridge,alpha);
        paint.y = mix(paint.y,dab.y+ridge,alpha);
        paint.z = mix(paint.z,dab.z+ridge,alpha);
        paint.w = mix(paint.w,dab.w,alpha);
    }
    return paint;
}
} // namespace stream
