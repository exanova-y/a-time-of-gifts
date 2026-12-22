__device__ float sample(const float* a,float x,float y) {
    x=fminf(fmaxf(x,0),510.999f);
    y=fminf(fmaxf(y,0),318.999f);
    int p=(int)y*512+(int)x;
    float u=x-(int)x,v=y-(int)y;
    return (1-v)*((1-u)*a[p]+u*a[p+1])+v*((1-u)*a[p+512]+u*a[p+513]);
}
extern "C" __global__ void flow(const float* prev, float* out, const float* poses, int n, float t) {
    int x=blockIdx.x*16+threadIdx.x, y=blockIdx.y*16+threadIdx.y;
    int p=y*512+x, k=320*512;
    float u=x-prev[p]-.44f-.31f*sinf(y*.068f+t);
    float v=y-prev[k+p]-.22f*cosf(x*.054f+t);
    float a=sample(prev,u,v)*.98f, b=sample(prev+k,u,v)*.98f;
    float c=sample(prev+2*k,u,v)*.962f;
    for (int j=0;j<n;++j) {
        const float* q=poses+6*j;
        float dx=(x-q[0])*q[4],dy=(y-q[1])*q[4];
        float r=dx*dx+dy*dy;
        if (r>13) continue;
        float g=__expf(-.68f*r);
        a+=g*(q[2]*.0054f-dy*q[5]);
        b+=g*(q[3]*.0054f+dx*q[5]);
        c+=g*(.51f*dy*copysignf(1,q[2])+.24f*q[5]);
    }
    out[p]=a; out[k+p]=b; out[2*k+p]=c;
}
