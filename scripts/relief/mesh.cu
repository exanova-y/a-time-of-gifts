// The high word orders fragments by reciprocal camera depth. The low word
// carries either the material index or perspective-correct texture coordinates.
using Hit = unsigned long long;

extern "C" __global__ void raster(const float3 *vertices, const int3 *faces,
        int count, const float *camera, int scale, Hit *buffer,
        const unsigned char *transmission, float shutter) {
    int i = blockIdx.x*blockDim.x + threadIdx.x;
    if (i >= count) return;
    int3 face = faces[i];
    int ids[] = {face.x, face.y, face.z};
    float3 q[3];
    for (int j=0; j<3; ++j) {
        float3 p = vertices[ids[j]];
        float x = p.x-camera[0], y = p.y-camera[1], z = p.z-camera[2];
        float d = x*camera[9] + y*camera[10] + z*camera[11];
        if (d < .1f) return;
        float u = x*camera[3] + y*camera[4] + z*camera[5];
        float v = x*camera[6] + y*camera[7] + z*camera[8];
        q[j] = {(512 + camera[12]*u/d)*scale, (320 + camera[12]*v/d)*scale, 1/d};
    }
    float3 a=q[0], b=q[1], c=q[2];
    int left = max(0, int(fminf(a.x,fminf(b.x,c.x))));
    int top = max(0, int(fminf(a.y,fminf(b.y,c.y))));
    int right = min(scale*1024-1, int(fmaxf(a.x,fmaxf(b.x,c.x))));
    int bottom = min(scale*640-1, int(fmaxf(a.y,fmaxf(b.y,c.y))));
    float bx=b.x-a.x, by=b.y-a.y, cx=c.x-a.x, cy=c.y-a.y;
    float det=bx*cy-by*cx;
    if (fabsf(det)<1e-7f) return;
    for (int y=top; y<=bottom; ++y) for (int x=left; x<=right; ++x) {
        float u=x+.5f-a.x, v=y+.5f-a.y;
        float s=(u*cy-v*cx)/det, t=(v*bx-u*by)/det, r=1-s-t;
        if (fminf(r,fminf(s,t)) < -.0001f) continue;
        // Alpha-to-coverage leaves the depth test intact for the body and
        // folded wings underneath. Interleave the three shutter samples.
        if (transmission && transmission[i]) {
            int rank = ((x^y)&1)*2 + (y&1);
            if ((rank+shutter)*63.75f < transmission[i]) continue;
        }
        float w[] = {r*a.z, s*b.z, t*c.z};
        float near=w[0]+w[1]+w[2];
        unsigned code = i;
        if (scale==1) {
            float tx=0, ty=0;
            for (int j=0; j<3; ++j) {
                tx += w[j]*(ids[j]%257);
                ty += w[j]*(ids[j]/257);
            }
            code = __float2uint_rn(tx*128/near) | (__float2uint_rn(ty*128/near)<<16);
        }
        atomicMax(buffer+y*1024*scale+x, (Hit(__float_as_uint(near))<<32) | code);
    }
}

extern "C" __global__ void textureMesh(const Hit *hits, const uchar3 *src,
                                        uchar3 *out, float *z) {
    int i=blockIdx.x*blockDim.x+threadIdx.x;
    Hit h=hits[i];
    float x=fminf(1022.999f,fmaxf(0,(h&65535)/32.f-.5f));
    float y=fminf(638.999f,fmaxf(0,((h>>16)&65535)/32.f-.5f));
    int base=int(y)*1024+int(x);
    float u=x-int(x), v=y-int(y);
    float3 color={};
    for (int j=0; j<4; ++j) {
        uchar3 c=src[base+(j%2)+(j/2)*1024];
        float w=(j%2 ? u : 1-u)*(j/2 ? v : 1-v);
        color.x+=w*c.x; color.y+=w*c.y; color.z+=w*c.z;
    }
    out[i]=make_uchar3(color.x+.5f,color.y+.5f,color.z+.5f);
    z[i]=__uint_as_float(h>>32);
}

extern "C" __global__ void plumage(const Hit *hits, const uchar3 *colors,
        const float *z0, const float *z1, const float *mix, float4 *layer) {
    int i=blockIdx.x*blockDim.x+threadIdx.x;
    int base=(i/1024)*4096+(i%1024)*2;
    float4 c={};
    for (int j=0; j<4; ++j) {
        Hit h=hits[base+(j%2)+(j/2)*2048];
        if (!h) continue;
        float d=__uint_as_float(h>>32);
        float w=.25f*((d>z0[i])*(1-mix[i]) + (d>z1[i])*mix[i]);
        uchar3 v=colors[unsigned(h)];
        c.x+=w*v.x; c.y+=w*v.y; c.z+=w*v.z; c.w+=w;
    }
    layer[i]=c;
}

// A rim on the sunward side of the visible feather silhouette. Keep the
// premultiplied coverage so fine tips never spill light onto the landscape.
extern "C" __global__ void rim(const float4 *ink, const float *light, float4 *out) {
    int i=blockIdx.x*blockDim.x+threadIdx.x;
    float4 c=ink[i];
    if (c.w>0) {
        float edge=0;
        for (int j=1; j<=4; ++j) {
            float x=fmaxf(0,fminf(1022.999f,i%1024+light[0]*j*1.85f));
            float y=fmaxf(0,fminf(638.999f,i/1024+light[1]*j*1.85f));
            int p=int(x)+int(y)*1024;
            float u=x-int(x), v=y-int(y);
            float top=ink[p].w*(1-u)+ink[p+1].w*u;
            float bottom=ink[p+1024].w*(1-u)+ink[p+1025].w*u;
            edge+=fmaxf(0,c.w-top*(1-v)-bottom*v)*(5-j)*.1f;
        }
        float maxColor=255*c.w;
        c.x=fminf(maxColor,c.x+edge*light[3]*220);
        c.y=fminf(maxColor,c.y+edge*light[4]*220);
        c.z=fminf(maxColor,c.z+edge*light[5]*220);
    }
    out[i]=c;
}
