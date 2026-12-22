// Time is measured in bass pulses. The grass grows on 4–6, then dawn on 6–8.
__device__ float rise(float a, float b, float x) {
    x=__saturatef((x-a)/(b-a));
    return x*x*(3-2*x);
}

__device__ float randomUnit(unsigned i) {
    i ^= i>>16; i *= 0x7feb352du;
    i ^= i>>15; i *= 0x846ca68bu;
    return (i^(i>>16))*2.32830644e-10f;
}

__device__ float patch(float x, float y) {
    return .38f*sinf(.013f*x+.026f*y) + .34f*sinf(.033f*x-.017f*y)
         + .19f*sinf(.079f*x+.06f*y) + .09f*sinf(.19f*x-.15f*y);
}

__device__ float rootTime(float x, float y) {
    return 4.33f + .86f*__saturatef((640-y)/235) + .34f*patch(x,y);
}

// Each blade is rooted in one clump. The nearer rows cover the distant rows.
extern "C" __global__ void stems(float pulse, unsigned *cover) {
    unsigned id=blockIdx.x*blockDim.x+threadIdx.x;
    float x=1088*randomUnit(id*7+1)-32;
    float y=430+300*randomUnit(id*7+2)+18*sinf(.011f*x);
    float start=rootTime(x,y)-.16f+.24f*randomUnit(id*7+3);
    float grown=rise(start,start+.77f,pulse);
    if (grown<.01f) return;
    float size=.55f+.75f*rise(430,670,y);
    float length=size*(33+88*randomUnit(id*7+4))*grown;
    float lean=.21f+.43f*sinf(.008f*x-2.6f*pulse+.022f*y)
              +.64f*(randomUnit(id*7+5)-.5f);
    float width=(1+2.7f*randomUnit(id*7+6))*size*grown;
    bool plume=randomUnit(id*7+7)>.85f;
    for (int row=min(639,int(y)); row>=max(0,int(y-length)); --row) {
        float u=__saturatef((y-row)/length);
        float head=plume ? rise(.63f,.88f,u)*rise(1,.91f,u) : 0;
        float at=x+length*u*(lean*(.33f+.67f*u)-.09f*(1-u));
        float w=width*(1-.87f*u+1.4f*head);
        for (int col=max(0,int(at-w)); col<=min(1023,int(at+w+1)); ++col) {
            float edge=__saturatef(w+.45f-fabsf(col-at));
            float alpha=edge*grown*(.57f+.3f*head);
            if (alpha<.025f) continue;
            unsigned tone=255*__saturatef(.18f*u+.62f*head+.35f*randomUnit(id));
            unsigned code=(unsigned(y*64)<<16) | (tone<<8) | unsigned(255*alpha);
            atomicMax(cover+row*1024+col,code);
        }
    }
}

extern "C" __global__ void dawn(float pulse, const unsigned *cover,
        const unsigned char *night, const unsigned char *field,
        const float *z0, const float *z1, unsigned char *rgb, float *depth) {
    int i=blockIdx.x*blockDim.x+threadIdx.x;
    float x=i%1024, y=i/1024;
    float tuft=patch(x,y);
    float soil=rise(384,437,y+19*tuft)*rise(4,5.95f,pulse)
              *rise(-.17f,.52f,pulse-rootTime(x,y));
    float sky=1-rise(357,438,y);
    float light=rise(6,7.39f,pulse+.08f*tuft-.28f*sky*(1-y/402));
    float glow=sky*light*(1-rise(7.08f,8,pulse));
    float ridge=rise(6.58f,8,pulse+.46f*__saturatef(y/400)+.18f*tuft);
    float day=fmaxf(soil,ridge);
    day=fmaxf(day,rise(7.66f,8,pulse));
    unsigned blade=cover[i];
    float a=(blade&255)/255.f*(1-rise(6.05f,7.85f,pulse));
    float tip=((blade>>8)&255)/255.f;
    depth[i]=z0[i]+(z1[i]-z0[i])*day;
    float sun[]={255,228,181}, leaf[]={37+181*tip,63+152*tip,38+115*tip};
    float shade[]={.48f,.52f,.60f};
    for (int k=0; k<3; ++k) {
        float c=night[3*i+k];
        c+=glow*(.72f*sun[k]-.56f*c);
        float illumination=shade[k]+(1-shade[k])*light;
        float grass=field[3*i+k]*illumination;
        c+=day*(grass-c);
        c+=a*(leaf[k]*(.72f+.28f*light)-c);
        rgb[3*i+k]=__float2uint_rn(fminf(255,c));
    }
}

// The ground and the clouds share the same bristles as the landscape painter.
// Offset the pigment clock for each mark so adjacent strokes keep different hues.
__device__ float pigment(float x, float y, float t, const unsigned char *night,
                         const unsigned char *field, float *rgb) {
    int p=min(639,max(0,int(y)))*1024+min(1023,max(0,int(x)));
    float land=rise(373,418,y+13*patch(x,y));
    float grass=rise(-.18f,1.43f,t-rootTime(x,y));
#if SPAN > 1
    grass*=rise(4,4.35f,t);
#endif
    float high=__saturatef(1-y/402);
    float air=t-.22f*high+.11f*patch(x,y*.28f);
    float blue=rise(5.87f,6.73f,air);
    float ridge=rise(6.93f,7.82f,air);
    float sun=rise(5.86f,7.65f,t);
    float value=.3f*night[3*p]+.5f*night[3*p+1]+.2f*night[3*p+2];
#ifdef MIDPOINT
    float terrain=.3f*field[3*p]+.5f*field[3*p+1]+.2f*field[3*p+2];
    value=.5f*(value+terrain+43);
#endif
    float aqua[]={149-89*high,224-37*high,212-12*high};
    float shade[]={.51f,.59f,.66f};
    float finish=rise(7.66f,8,t);
    for (int k=0; k<3; ++k) {
        float old=night[3*p+k], day=field[3*p+k];
        float leaf=day*(shade[k]+(1-shade[k])*sun);
        float soil=old+grass*(leaf-old);
        float sky=old+blue*(aqua[k]+.54f*(value-143)-old);
        sky+=ridge*(day-sky);
        float tone=sky+land*(soil-sky);
        rgb[k]=tone+finish*(day-tone);
    }
    return finish+(1-finish)*(ridge+land*(grass-ridge));
}

extern "C" __global__ void wash(float t, const unsigned char *night,
        const unsigned char *field, const float *z0, const float *z1,
        unsigned char *base, float *depth) {
    int i=blockIdx.x*blockDim.x+threadIdx.x;
    float rgb[3];
    float day=pigment(i%1024,i/1024,t,night,field,rgb);
    depth[i]=z0[i]+day*(z1[i]-z0[i]);
    for (int k=0; k<3; ++k) base[3*i+k]=255*__saturatef(rgb[k]/255);
}

extern "C" __global__ void sweep(float t, const unsigned char *night,
        const unsigned char *field, Mark *marks, unsigned *bins, int words) {
    int i=blockIdx.x*blockDim.x+threadIdx.x;
    unsigned seed=(i+1)*2654435761u;
    bool cloud=i<2048;
    float x=cloud ? 1216*rnd(seed)-192 : 1120*rnd(seed)-48;
    float y=cloud ? 415*rnd(seed)-18 : 413+298*rnd(seed)+16*sinf(.011f*x);
    float lag=rnd(seed)-.5f;
    float start=cloud ? 5.95f+.26f*lag-.14f*y/400 : rootTime(x,y)+.47f*lag;
    // Only the landscape clock stretches. Sweep speed and wind follow the piano.
    float beat=6+(t-6)*SPAN;
    float delay=(SPAN-1)*randomUnit(i+901u)*(cloud ? 1.42f : 1.16f);
    float age=(t-start)*SPAN-delay;
    if (age<=0) return;
    Mark &m=marks[i];
    float rank=rnd(seed);
    float size=cloud ? 2.8f+14*rank*rank : (i<4352 ? 5+8*rank : 1.4f+4*rank);
    if (!cloud) size*=.44f+.56f*rise(410,525,y);
    float wind=.34f+.32f*sinf(.009f*x+.019f*y-1.65f*beat);
    float angle=cloud ? .055f*sinf(.027f*y+.004f*x)+.18f*(rnd(seed)-.5f)
                      : wind-1.57f+.78f*(rnd(seed)-.5f);
    sincosf(angle,&m.dy,&m.dx);
    m.depth=0;
    m.width=size;
    m.length=cloud ? 27+6*size : (10+3.4f*size)*(.66f+.58f*rise(390,640,y));
    m.curve=(rnd(seed)-.5f)*(cloud ? .52f : 1.24f);
    m.x=x+m.dx*m.length;
    m.y=y+m.dy*m.length;
    m.reach=-1+2.18f*rise(0,cloud ? .68f : .83f,age);
    float lift=rise(6.84f,7.95f,t+.26f*lag+.1f*patch(x,y));
    m.pressure=(.42f+.44f*rnd(seed))*rise(0,.34f,age)*(1-lift);
#if SPAN > 1
    m.pressure*=rise(4,4.2f,t)*(1-rise(7.7f,8,t));
#endif
    if (m.pressure<.005f) return;
    float offset=cloud ? -.29f*lag : -.84f*lag;
    pigment(m.x,cloud ? m.y : fmaxf(m.y,400),t+offset,night,field,m.color);
    float gold=rnd(seed)-.5f, light=42*(rnd(seed)-.5f);
    m.color[0]+=light+gold*30;
    m.color[1]+=light+gold*12;
    m.color[2]+=light-gold*27;
    bin(m,bins,i,words);
}
