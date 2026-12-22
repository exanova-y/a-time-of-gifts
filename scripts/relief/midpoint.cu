// Match within the same brush layer and screen tile. Keep the reference
// for the life of the incoming stroke so movement never changes its partner.
__device__ Mark localBrush(const Mark *sky, const unsigned *tiles, int words,
                           const Mark &m, int i) {
    int tile=int(m.y/16)*64+int(m.x/16);
    int lo=i<1650 ? 0 : i<10550 ? 1650 : 10550;
    int hi=i<1650 ? 1650 : i<10550 ? 10550 : 24550;
    float best=1e9f;
    int match=-1;
    for (int w=lo/32; w<(hi+31)/32; ++w) {
        unsigned bits=tiles[tile*words+w];
        for (; bits; bits&=bits-1) {
            int j=w*32+__ffs(bits)-1;
            if (j<lo || j>=hi) continue;
            float x=sky[j].x-m.x, y=sky[j].y-m.y;
            float d=x*x+y*y;
            if (d<best) { best=d; match=j; }
        }
    }
    return match<0 ? m : sky[match];
}

struct Brush {
    float angle, width, length, curve;
};

__device__ Brush bisect(Brush a, Brush b, float u) {
    // Follow just the branch containing this frame. Dimensions change by
    // ratios. Bias the central tangent toward the horizontal wind.
    for (int level=0; level<6; ++level) {
        float angle=.5f*(a.angle+b.angle);
        if (!level) angle*=.26f;
        Brush mid={angle,sqrtf(a.width*b.width),sqrtf(a.length*b.length),
                   .5f*(a.curve+b.curve)};
        if (u<.5f) { b=mid; u*=2; }
        else { a=mid; u=2*u-1; }
    }
    return {a.angle+u*(b.angle-a.angle),a.width+u*(b.width-a.width),
            a.length+u*(b.length-a.length),a.curve+u*(b.curve-a.curve)};
}

extern "C" __global__ void between(float t, const unsigned char *night,
        const unsigned char *field, const Mark *sky, const unsigned *tiles,
        const Mark *day, Mark *source, Mark *marks, unsigned *bins, int words, int n) {
    int i=blockIdx.x*blockDim.x+threadIdx.x;
    if (i>=n) return;
    Mark m=day[i];
    bool cloud=m.y<395;
    if (!m.age) source[i].width=0;
    if (m.pressure<.01f) return;
    float lag=m.key-.5f;
    float amount;
    if (cloud) {
        float u=rise(5.78f,7.99f,t+.16f*lag+.05f*patch(m.x,m.y));
        if (u<=0) return;
        Mark &a=source[i];
        // In the cached copy, age and key hold the unwrapped destination
        // angle and nearest horizontal axis. The live mark keeps its clock.
        if (!a.width) {
            a=localBrush(sky,tiles,words,m,i);
            a.angle=atan2f(a.dy,a.dx);
            a.age=atan2f(m.dy,m.dx);
            if (a.dx*m.dx<0) {
                a.angle=atan2f(-a.dy,-a.dx);
                a.curve=-a.curve;
            }
            a.key=m.dx<0 ? copysignf(3.14159265f,a.age) : 0;
            a.angle=a.key+atan2f(sinf(a.angle-a.key),cosf(a.angle-a.key));
        }
        float end=atan2f(m.dy,m.dx);
        a.age+=atan2f(sinf(end-a.age),cosf(end-a.age));
        Brush b=bisect({a.angle-a.key,a.width,a.length,a.curve},
                       {a.age-a.key,m.width,m.length,m.curve},u);
        sincosf(b.angle+a.key,&m.dy,&m.dx);
        m.width=b.width;
        m.length=b.length;
        m.curve=b.curve;
        amount=rise(0,.19f,u)*(1-rise(.69f,1,u));
    } else {
        // Keep the meadow's original geometry, stroke order and bristle index.
        float age=t-rootTime(m.x,m.y)+.39f*lag;
        amount=rise(-.26f,.36f,age)*(1-rise(1.13f,1.95f,age));
    }
    m.pressure*=amount*rise(4,4.35f,t)*(1-rise(7.76f,8,t));
    if (m.pressure<=.005f) return;
    float rgb[3];
    pigment(m.x,m.y,t+.32f*lag,night,field,rgb);
    for (int k=0;k<3;++k) m.color[k]=rgb[k]+.78f*m.tint[k];
    marks[i]=m;
    bin(m,bins,i,words);
}
