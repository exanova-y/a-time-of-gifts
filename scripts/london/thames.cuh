#pragma once
#include "pigment.cuh"
#include "snow.cuh"
#include "height.cuh"
#include "river.cuh"

namespace london {
using Byte = unsigned char;
using water::bell;
using water::mix;
using water::ramp;

struct Controls {
    float camera = 0, motion = 1, light = 1;
    bool height = false, river = false;
};

struct Frame {
    const float4 *a, *b;
    float fraction, t, gust, clearing;
    Controls controls;
};

__device__ float4 guide(Frame f, int x, int y) {
    int i = min(318,y/2)*512+min(510,x/2);
    float4 result = {};
    float u = __saturatef(x*.5f - i%512), v = __saturatef(y*.5f - i/512);
    for (int j=0; j<=1; ++j) for (int k=0; k<=1; ++k) {
        int n = i+j*512+k;
        float w = (k ? u : 1-u)*(j ? v : 1-v);
        float4 a = f.a[n], b = f.b[n];
        result.x += w*mix(a.x,b.x,f.fraction);
        result.y += w*mix(a.y,b.y,f.fraction);
        result.z += w*mix(a.z,b.z,f.fraction);
        result.w += w*mix(a.w,b.w,f.fraction);
    }
    return result;
}

__device__ float river(float x, float y) {
    float u = (x-511.5f)*414/640+367.5f, v = (y+.5f)*414/640-.5f;
    return water::thames(u,v);
}

__device__ float2 current(Frame f, float x, float y, float4 field, float wet) {
    // Preserve the brick bank. The guide transports strokes only in open water.
    float scale = f.controls.motion * wet * ramp(335,570,y);
    return make_float2(x - scale*8*tanhf(.29f*field.x),
                       y - scale*5*tanhf(.45f*field.y));
}

struct Exposure {
    float sky, amber, fog, sparkle;
};

__device__ Exposure lighting(Frame f, float x, float y, float4 g, float4 field, float wet) {
    float t = f.t, p = t/7.f;
    float local = tanhf(field.w/24);
    float shaft = bell((x-840+712*p+.21f*(y-330))/252);
    float glow = f.clearing*(.43f+.77f*shaft);
    float sky = .76f + f.controls.light*(.12f*local+.21f*glow);
    float mist = water::noise(x*.004f+t*.23f, y*.011f-t*.08f);
    float cloud = (1-g.x)*bell((y-281)/116);
    float fog = cloud*(.15f+f.controls.light*(.27f*mist-.11f*glow+.09f*local));
    float lamp = bell((x-64)/82)*bell((y-94)/96);
    float tower = bell((x-596)/31)*bell((y-201)/39);
    float amber = (.85f*lamp+.52f*tower)*(1 + f.controls.light*(.45f*glow-.28f*local));
    float ridge = __saturatef(g.w*9)*bell((cosf(g.y+.55f)-.75f+p)/.38f);
    float shimmer = wet*(27*f.controls.motion*tanhf(field.z/16) + 6*local);
    float sparkle = f.controls.light*(shimmer + 16*ridge*(.35f+glow));
    return {sky, amber, fmaxf(0,fog), sparkle};
}

__device__ float color(int c, float base, float warm, float snow, Exposure e) {
    float blue = c==0 ? 1.16f : (c==1 ? 1.035f : .94f);
    float gold = c==0 ? .21f : (c==1 ? .67f : 1.f);
    float gain = mix(blue*e.sky, 1.09f, warm);
    float value = base*gain + (c==0 ? 9 : 3);
    value = mix(value, 197-10*c,e.fog*(1-.73f*warm));
    value += e.amber*gold*45 + e.sparkle*(.63f+gold*warm*1.65f);
    float frost = mix(247-10*c, 144+55*c, __saturatef(e.amber+warm));
    value = mix(value, frost, snow);
    float excess = fmaxf(0,value-226);
    return fmaxf(0,value-excess+29*excess/(29+excess));
}

__device__ float3 material(const Byte* oil, float u, float v, Frame f, float4 field, Exposure& e) {
    float wet = f.controls.river ? 0.f : river(u,v);
    auto flow = current(f,u,v,field,wet);
    float m = f.controls.motion;
    thames::Paint paint = {flow,0,0};
    if (f.controls.height) paint = thames::paint(oil,u,v,f.t*m,f.gust*m,wet,flow);
    auto point = paint.point;
    if (f.controls.height && wet>0 && river(point.x,point.y)<=0) point = make_float2(u,v);
    e.sparkle += paint.sky;
    e.amber += 1.95f*paint.gold;
    return make_float3(water::sample(oil,point.x,point.y),water::sample(oil+1,point.x,point.y),
                       water::sample(oil+2,point.x,point.y));
}

__device__ float3 pigmentAt(const Byte* oil, const float4* channel, float u, float v,
                           Frame f, float4 field, Exposure& e) {
    float feather = 2+9*bell((v-348)/36);
    float cover = f.controls.river ? ramp(-4,feather,stream::edge(u,v)) : 0;
    if (cover<=0) return material(oil,u,v,f,field,e);
    float4 dab = stream::strokes(channel,u,v);
    e.amber += cover*2.55f*dab.w;
    if (cover>=1) return make_float3(dab.x,dab.y,dab.z);
    return make_float3(mix(water::sample(oil,u,v),dab.x,cover),
                       mix(water::sample(oil+1,u,v),dab.y,cover),
                       mix(water::sample(oil+2,u,v),dab.z,cover));
}

__global__ void develop(const Byte* oil, const float4* surface, Byte* out, Frame f,
                        const float4* channel) {
    int x = blockIdx.x*16+threadIdx.x, y = blockIdx.y*16+threadIdx.y;
    int i = y*1024+x;
    // Optional level travel has its own clock and never changes the horizon.
    float advance = .052f*f.controls.camera*ramp(0,7,f.t)*surface[i].x;
    float u = mix(x,598,advance), v = mix(y,326,advance);
    int sx = __float2int_rn(u), sy = __float2int_rn(v);
    float4 g = surface[sy*1024+sx];
    float4 field = guide(f,sx,sy);
    if (f.controls.river) {
        float sky = ramp(-12,-2,stream::edge(u,v));
        if (sky>0) field.w = mix(field.w,guide(f,sx,180).w,sky);
    }
    float wet = f.controls.river ? 0.f : river(u,v);
    auto e = lighting(f,u,v,g,field,wet*(f.controls.height ? .24f : 1.f));
    float3 dab = pigmentAt(oil,channel,u,v,f,field,e);
    float warm = ramp(5,54,dab.z-dab.x);
    float snow = londonSnow::coverage(x,y,f.t*f.controls.motion,f.gust*f.controls.motion,g.x);
    float grain = (water::random01(i)-.5f)*5;
    for (int c=0; c<3; ++c) {
        float ink = c==0 ? dab.x : c==1 ? dab.y : dab.z;
        out[3*i+c] = __float2uint_rn(__saturatef((color(c,ink,warm,snow,e)+grain)/255)*255);
    }
}
} // namespace london
