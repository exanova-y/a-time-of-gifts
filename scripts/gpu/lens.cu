__device__ float arc(float x,float y,float ca,float sa,float aspect,float radius) {
    float a=x*ca+y*sa, b=(y*ca-x*sa)*aspect;
    return sqrtf(a*a+b*b)-radius;
}
__device__ float bell(float x,float width) {
    return __expf(-x*x/(width*width));
}
__device__ float profile(float x,float y,int c,float dx,float dy) {
    // Radii and centres are in coordinates of the uncropped station photograph.
    float small=arc(x-505-.56f*dx,y-292-.56f*dy,.784f,.621f,.914f,111.f);
    float wide=arc(x-393-dx,y-457-dy,.879f,.477f,.956f,269.f);
    float power=fminf(1,fmaxf(.12f,.57f+(y-x+213)*.0037f));
    float edge=power*(c==0?16.f:(c==1?43.f:103.f));
    float smallRing=edge*(.56f*bell(small+2,6)+.44f*bell(small+10,17));
    float spectrum=(c-1)*6.f;
    float tint=bell(wide-spectrum,9.f)+.42f*bell(wide,23.f);
    float inner=power*bell(small+4+.55f*spectrum,6.f);
    return .95f*smallRing+(c==0?28.f:(c==1?47.f:57.f))*tint+31.f*inner;
}
// Estimate the illumination under each ring along its local radial direction.
// Leave occluding objects and textured edges in place.
__device__ float exposure(const unsigned char* src,int px,int py,int ch,
                          float x,float y,float radius,float w) {
    float r=hypotf(x,y)+1e-5f;
    int i=__float2int_rn(1.39f*x*w/r), j=__float2int_rn(1.39f*y*w/r);
    int q=(min(639,max(0,py+j))*1024+min(1023,max(0,px+i)))*3+ch;
    int t=(min(639,max(0,py-j))*1024+min(1023,max(0,px-i)))*3+ch;
    float a=src[q],b=src[t],l=src[(py*1024+px)*3+ch];
    float contrast=fabsf(a-b);
    float glow=l-.5f*(a+b);
    return fmaxf(0,glow)*bell(contrast,105)*bell(radius,w*.7f);
}
extern "C" __global__ void sweep(const unsigned char *src, unsigned char *dst,
                                 float phase,float top,const unsigned char *plate) {
    int px=blockIdx.x*16+threadIdx.x,py=blockIdx.y*16+threadIdx.y;
    int p=(py*1024+px)*3;
    float x=px*.71875f,y=top+py*.71875f;
    float dx=-72*cosf(phase),dy=24*sinf(phase+.78f);
    float sun=1-bell(hypotf(x-520,y-227),89);
    for(int c=0;c<3;c++) {
        float a=arc(x-505,y-292,.784f,.621f,.914f,111.f);
        float b=arc(x-393,y-457,.879f,.477f,.956f,269.f);
        float old=exposure(plate,px,py,c,x-505,y-292,a,19.f)
                  +exposure(plate,px,py,c,x-393,y-457,b,26.f);
        if(plate!=src) old*=bell(src[p+c]-float(plate[p+c]),24.f);
        float light=profile(x,y,c,dx,dy);
        float base=src[p+c];
        float mask=sun*fminf(1,(255-base)/65.f);
        float value=base+mask*light-sun*old*.88f;
        dst[p+c]=(unsigned char)fminf(255,fmaxf(0,value));
    }
}
