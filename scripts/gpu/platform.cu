__device__ float3 project(float4 v, float top, bool shadow) {
    if(shadow) {
        v.x -= .49f*v.y;
        v.z -= 1.84f*v.y;
        v.y = 0;
    }
    float k = 815.f/fmaxf(.65f, v.z);
    return make_float3((368 + k*v.x)*2048/736, (505-top+k*(1.36f-v.y))*2048/736, k);
}
__device__ float cross2(float x, float y, float u, float v) { return x*v-y*u; }

extern "C" __global__ void raster(const float4* vertices, const int* strips,
                                  unsigned* depth, unsigned* shadow, float top) {
    int i=blockIdx.y, j=(i+1)%gridDim.y;
    const float4* ring=vertices+strips[blockIdx.x]*gridDim.y;
    float4 a=ring[i], b=ring[j], c=ring[i+gridDim.y], d=ring[j+gridDim.y];
    if(threadIdx.x>=32) a=d;
    bool floor=blockIdx.z;
    float3 p=project(a,top,floor), q=project(b,top,floor), r=project(c,top,floor);
    int left=max(0,__float2int_rd(fminf(p.x,fminf(q.x,r.x))));
    int right=min(2047,__float2int_ru(fmaxf(p.x,fmaxf(q.x,r.x))));
    int up=max(0,__float2int_rd(fminf(p.y,fminf(q.y,r.y))));
    int down=min(1279,__float2int_ru(fmaxf(p.y,fmaxf(q.y,r.y))));
    if(left>right || up>down) return;
    float ux=q.x-p.x, uy=q.y-p.y, vx=r.x-p.x, vy=r.y-p.y;
    float det=cross2(ux,uy,vx,vy);
    if(fabsf(det)<1e-6f) return;
    int width=right-left+1;
    for(int n=threadIdx.x%32; n<width*(down-up+1); n+=32) {
        int x=left+n%width, y=up+n/width;
        float rx=x+.5f-p.x, ry=y+.5f-p.y;
        float u=cross2(rx,ry,vx,vy)/det, v=cross2(ux,uy,rx,ry)/det, w=1-u-v;
        if(fminf(w,fminf(u,v))<-.0001f) continue;
        int k=y*2048+x;
        if(floor) atomicMax(shadow+k,1u);
        else {
            unsigned z=__float2uint_rn(4096*(w*p.z+u*q.z+v*r.z));
            unsigned cloth=__float2uint_rn(w*a.w+u*b.w+v*c.w);
            atomicMax(depth+k,(z<<8)|cloth);
        }
    }
}

__device__ float gaussian(float x) {return __expf(-x*x);}
__device__ int index(int x,int y) {
    return min(1279,max(0,y))*2048 + min(2047,max(0,x));
}
extern "C" __global__ void develop(const unsigned char* src, unsigned char* out,
                                   unsigned char* plate,
                                   const unsigned* depth,const unsigned* shadow,float top) {
    int x=blockIdx.x*16+threadIdx.x, y=blockIdx.y*16+threadIdx.y;
    float px=(x+.5f)*.71875f-.5f, py=(y+.5f)*.71875f-.5f+top;
    float u=fmaxf(0,px-(int)px), v=py-(int)py;
    int p=((int)py*736+(int)px)*3, k=(1024*y+x)*3;
    float alpha=0, tone=0, rim=0, shade=0, fog=0;
    // Integrate the aperture over the silhouettes. Backlight catches the
    // outline only where the neighbouring sample lies beyond this person.
    for(int j=-3;j<=4;j++) for(int i=-3;i<=4;i++) {
        int a=x*2+i,b=y*2+j;
        float weight=gaussian((i-.5f)*.43f)*gaussian((j-.5f)*.43f)*.060477f;
        shade+=shadow[index(a+i,b+j)]*(1.f/64);
        unsigned hit=depth[index(a,b)];
        if(!hit) continue;
        float scale=(hit>>8)/4096.f;
        float edge=depth[index(a+(px<520?3:-3),b-3)] < hit*.94f;
        rim+=weight*edge;
        alpha+=weight;
        tone+=weight*(hit&255);
        fog+=weight*fminf(1,57.f/scale);
    }
    if(px<68) shade=alpha=tone=rim=fog=0;
    float light=gaussian((px-517)/315)*gaussian((py-310)/302);
    float halo=gaussian((px-538)/218)*gaussian((py-253)/246);
    unsigned hash=(x+1024*y)*2654435761u;
    float noise=(((hash^(hash>>16))&255)/255.f-.5f)*4;
    for(int c=0;c<3;c++) {
        int q=p+c;
        float bg=(1-v)*((1-u)*src[q]+u*src[q+3])+v*((1-u)*src[q+2208]+u*src[q+2211]);
        plate[k+c]=(unsigned char)bg;
        bg*=1-shade*.37f;
        float tint=c==0?.39f:(c==1?.69f:1.f);
        float coat=alpha*(9+noise) + tone*.19f + tint*(alpha*(17+72*light+44*halo)+fog*24);
        float glint=(c==0?.32f:(c==1?.73f:1))*rim*(11+173*light);
        float value=bg*(1-alpha)+coat+glint;
        out[k+c]=(unsigned char)fminf(255,fmaxf(0,value));
    }
}
