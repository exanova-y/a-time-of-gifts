#pragma once
#include "../journey/water.cuh"

namespace thames {
using water::bell;
using water::mix;
using water::ramp;
using water::random01;

// Approximate the view from the embankment. Distances are in metres.
constexpr float eye = 3.1f, focal = 810.f, horizon = 314.f;

struct Surface {
    float height, dx, dz;
};

// Sum directional gravity waves. Each band loses contrast as its projected
// wavelength approaches a brush width, especially at the far side of the river.
__device__ void band(Surface& s, float2 pos, float t, float footprint,
                     int seed, float frequency, float steepness, float heading) {
    for (int j=0; j<7; ++j) {
        unsigned key = seed + j*6151u;
        float k = frequency*(.74f+.61f*random01(key));
        float a = heading + (random01(key+1)-.5f)*1.65f;
        float dx = sinf(a), dz = -cosf(a);
        float phase = k*(pos.x*dx + pos.y*dz) - sqrtf(9.81f*k)*t + 6.283f*random01(key+2);
        float weight = steepness*ramp(1.62f,.48f,k*footprint);
        float sn, cs;
        sincosf(phase, &sn, &cs);
        s.height += weight*sn/k;
        s.dx += weight*cs*dx;
        s.dz += weight*cs*dz;
    }
}

__device__ Surface swell(float2 pos, float t, float footprint) {
    Surface s = {};
    band(s,pos,t,footprint,71,2.6f,.017f,-.28f);
    band(s,pos,t,footprint,147,5.8f,.021f,.36f);
    return s;
}

__device__ Surface intersect(float x, float y, float t, float wind) {
    float2 ray = make_float2((x-512)/(y-horizon),focal/(y-horizon));
    float footprint = eye*ray.y/(y-horizon);
    float2 pos;
    Surface s = {};
    // Intersect the camera ray with the broad swells, then resolve shorter
    // waves only in the normal. They are too small to move the silhouette.
    for (int i=0; i<3; ++i) {
        pos = make_float2(ray.x*(eye-s.height),ray.y*(eye-s.height));
        s = swell(pos,t,footprint);
    }
    float height = s.height;
    band(s,pos,t,footprint,347,10.7f,.018f*(1+.24f*wind),-.43f);
    band(s,pos,t,footprint,127,19.2f,.014f*(1+.36f*wind),.13f);
    s.height = height;
    return s;
}

struct Paint {
    float2 point;
    float sky, gold;
};

// Light positions follow the bands of pigment beneath the lamps and tower.
// Sample their reflected footprints with the tilted surface normal.
__device__ float lights(float x, float y, float tilt) {
    float d = y-360;
    float bank = bell((x-376+.52f*d)/(31+.19f*d))*ramp(595,460,y);
    float tower = bell((x-595)/(9+.11f*d))*ramp(623,446,y);
    float far = bell((x-777)/(12+.24f*d)) + .65f*bell((x-942)/(12+.23f*d));
    return 1.45f*bank*bell((tilt-.20f)/.076f)
        + (.86f*tower+.72f*far)*bell((tilt-.062f)/.068f);
}

__device__ float bristles(const unsigned char* oil, float2 p) {
    // Use the strokes' local contrast to vary which part of the lamp a
    // ripple catches. Sampling at the displaced point keeps the two together.
    float center = water::sample(oil+1,p.x,p.y);
    float left = water::sample(oil+1,p.x-5,p.y);
    float right = water::sample(oil+1,p.x+5,p.y);
    return tanhf((center-.5f*(left+right))*.088f);
}

__device__ Paint paint(const unsigned char* oil, float x, float y,
                       float t, float wind, float wet, float2 flow) {
    if (wet<=0) return {flow,0,0};
    Surface s = intersect(x,y,t,wind);
    float depth = ramp(344,548,y);
    float scale = wet*(.42f+.58f*depth);
    float pitch = (y-horizon)/focal;
    float dot = (pitch + s.dz + s.dx*(x-512)/focal)/(1+s.dx*s.dx+s.dz*s.dz);
    float shift = -2*dot*s.dx;
    float2 point = make_float2(mix(flow.x,x+shift*54,scale),
                               mix(flow.y,y+(y-horizon)*s.height/(eye-s.height),scale));
    float ridge = bristles(oil,point);
    float texture = water::noise(point.x*.086f,point.y*.27f) - .5f;
    float tilt = 2*dot-pitch+.052f*ridge+.095f*texture;
    float sky = scale*(26*tanhf((tilt-pitch)*7) + 10*bell((tilt-.35f)/.088f));
    float gold = wet*lights(x+focal*shift+16*ridge,y,tilt)*ramp(.01f,.08f,dot);
    gold *= .76f + .32f*ridge + .41f*texture;
    return {point,sky,gold};
}
} // namespace thames
