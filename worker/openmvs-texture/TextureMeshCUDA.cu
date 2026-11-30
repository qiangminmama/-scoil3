#include "TextureMeshCUDA.h"
#include <cuda_runtime.h>
#include <math_constants.h>
#include <algorithm>
#include <cfloat>
#include <climits>
#include <cmath>
#include <cstdio>
#include <cstring>
#include <vector>

namespace MVS {
namespace {

__global__ void accumulateKernel(
    const uint32_t* faces, const float* grad, const uint8_t* image,
    uint32_t pixels, uint32_t faceCount, float* quality,
    uint32_t* area, float* colors) {
    const uint32_t i = blockIdx.x * blockDim.x + threadIdx.x;
    if (i >= pixels) return;
    const uint32_t f = faces[i];
    if (f == 0xffffffffu || f >= faceCount) return;
    atomicAdd(&quality[f], grad[i]);
    atomicAdd(&area[f], 1u);
    atomicAdd(&colors[f * 3u + 0u], static_cast<float>(image[i * 3u + 0u]));
    atomicAdd(&colors[f * 3u + 1u], static_cast<float>(image[i * 3u + 1u]));
    atomicAdd(&colors[f * 3u + 2u], static_cast<float>(image[i * 3u + 2u]));
}

__global__ void poissonKernel(
    const float* src, const float* boundary, const uint8_t* mask,
    const float* current, float* next, uint32_t width, uint32_t height,
    float bias, float* maxDelta) {
    const uint32_t i=blockIdx.x*blockDim.x+threadIdx.x;
    const uint32_t n=width*height;
    if (i>=n) return;
    const uint8_t m=mask[i];
    if (m==0 || m==128) {
        next[i*3u]=boundary[i*3u];
        next[i*3u+1u]=boundary[i*3u+1u];
        next[i*3u+2u]=boundary[i*3u+2u];
        return;
    }
    if (i<width || i+width>=n || i%width==0 || i%width==width-1) {
        next[i*3u]=boundary[i*3u];
        next[i*3u+1u]=boundary[i*3u+1u];
        next[i*3u+2u]=boundary[i*3u+2u];
        return;
    }
    #pragma unroll
    for (int c=0;c<3;++c) {
        const uint32_t p=i*3u+c;
        const float lapSrc=src[(i-width)*3u+c]+src[(i-1)*3u+c]+
            src[(i+1)*3u+c]+src[(i+width)*3u+c]-4.f*src[p];
        const float lapDst=boundary[(i-width)*3u+c]+boundary[(i-1)*3u+c]+
            boundary[(i+1)*3u+c]+boundary[(i+width)*3u+c]-4.f*boundary[p];
        const float rhs=bias*lapSrc+(1.f-bias)*lapDst;
        const float value=(current[(i-width)*3u+c]+current[(i-1)*3u+c]+
            current[(i+1)*3u+c]+current[(i+width)*3u+c]-rhs)*0.25f;
        next[p]=value;
        atomicMax(reinterpret_cast<int*>(maxDelta),
            __float_as_int(isfinite(value)?fabsf(value-current[p]):CUDART_INF_F));
    }
}

__global__ void batchPoissonKernel(
    const float* src, const float* boundary, const uint8_t* mask,
    const uint32_t* pixelPatches, const uint64_t* offsets,
    const uint32_t* widths, const uint32_t* heights,
    const float* current, float* next, uint64_t pixels,
    float bias, float* maxDelta) {
    const uint64_t i=(uint64_t)blockIdx.x*blockDim.x+threadIdx.x;
    if (i>=pixels) return;
    const uint32_t patch=pixelPatches[i];
    const uint64_t local=i-offsets[patch];
    const uint32_t width=widths[patch], height=heights[patch];
    const uint32_t x=(uint32_t)(local%width), y=(uint32_t)(local/width);
    const uint8_t m=mask[i];
    if (m==0 || m==128 || x==0 || y==0 || x+1==width || y+1==height) {
        next[i*3u]=boundary[i*3u];
        next[i*3u+1u]=boundary[i*3u+1u];
        next[i*3u+2u]=boundary[i*3u+2u];
        return;
    }
    #pragma unroll
    for (int c=0;c<3;++c) {
        const uint64_t p=i*3u+c;
        const float lapSrc=src[(i-width)*3u+c]+src[(i-1)*3u+c]+
            src[(i+1)*3u+c]+src[(i+width)*3u+c]-4.f*src[p];
        const float lapDst=boundary[(i-width)*3u+c]+boundary[(i-1)*3u+c]+
            boundary[(i+1)*3u+c]+boundary[(i+width)*3u+c]-4.f*boundary[p];
        const float rhs=bias*lapSrc+(1.f-bias)*lapDst;
        const float value=(current[(i-width)*3u+c]+current[(i-1)*3u+c]+
            current[(i+1)*3u+c]+current[(i+width)*3u+c]-rhs)*0.25f;
        next[p]=value;
        atomicMax(reinterpret_cast<int*>(maxDelta),
            __float_as_int(isfinite(value)?fabsf(value-current[p]):CUDART_INF_F));
    }
}

__global__ void floatToMaskedBGR8(
    const float* image, const uint8_t* mask, uint64_t pixels, uint8_t* output) {
    const uint64_t i=(uint64_t)blockIdx.x*blockDim.x+threadIdx.x;
    if (i>=pixels) return;
    if (mask[i]==0) {
        output[i*3u]=output[i*3u+1u]=output[i*3u+2u]=0;
        return;
    }
    #pragma unroll
    for (int c=0;c<3;++c)
        output[i*3u+c]=(uint8_t)max(0.f,min(255.f,roundf(image[i*3u+c]*255.f)));
}

__global__ void findContainingPatchesKernel(
    const uint32_t* labels, const int* rects, uint32_t count,
    uint32_t* parents) {
    const uint32_t i=blockIdx.x*blockDim.x+threadIdx.x;
    if (i>=count) return;
    const int* small=rects+(size_t)i*4;
    const uint64_t smallArea=(uint64_t)(uint32_t)small[2]*(uint32_t)small[3];
    uint32_t best=UINT32_MAX;
    uint64_t bestArea=ULLONG_MAX;
    for (uint32_t j=0;j<count;++j) {
        if (i==j || labels[i]!=labels[j])
            continue;
        const int* big=rects+(size_t)j*4;
        const uint64_t bigArea=(uint64_t)(uint32_t)big[2]*(uint32_t)big[3];
        if (bigArea<smallArea || (bigArea==smallArea && j>i))
            continue;
        if (small[0]<big[0] || small[1]<big[1] ||
            (int64_t)small[0]+small[2]>(int64_t)big[0]+big[2] ||
            (int64_t)small[1]+small[3]>(int64_t)big[1]+big[3])
            continue;
        if (bigArea<bestArea || (bigArea==bestArea && j<best)) {
            best=j;
            bestArea=bigArea;
        }
    }
    parents[i]=best;
}

bool ok(cudaError_t e) {
    if (e != cudaSuccess)
        fprintf(stderr, "CUDA error %d (%s) at %s:%d\n", (int)e, cudaGetErrorString(e), __FILE__, __LINE__);
    return e == cudaSuccess;
}

template<class T> struct DeviceArray {
    T* p=nullptr;
    ~DeviceArray() { cudaFree(p); }
    bool allocate(size_t n) { return ok(cudaMalloc(&p,std::max(size_t(1),n)*sizeof(T))); }
    bool upload(const T* src,size_t n) {
        return allocate(n) && (!n || ok(cudaMemcpy(p,src,n*sizeof(T),cudaMemcpyHostToDevice)));
    }
};

__global__ void lbpMessages(
    const uint32_t* offsets,const uint32_t* labels,const float* costs,
    const uint32_t* sources,const uint32_t* targets,const uint32_t* incomingOffsets,
    const uint32_t* incoming,const size_t* msgOffsets,const float* oldMsgs,
    float* newMsgs,uint32_t edges) {
    const uint32_t e=blockIdx.x*blockDim.x+threadIdx.x;
    if(e>=edges) return;
    const uint32_t src=sources[e],dst=targets[e];
    float minimum=FLT_MAX;
    for(uint32_t j=offsets[dst];j<offsets[dst+1];++j) {
        float best=FLT_MAX;
        for(uint32_t k=offsets[src];k<offsets[src+1];++k) {
            float value=costs[k]+((labels[k]==labels[j] && labels[k]!=0)?0.f:1000.f);
            for(uint32_t a=incomingOffsets[src];a<incomingOffsets[src+1];++a) {
                const uint32_t previous=incoming[a];
                if(sources[previous]!=dst)
                    value+=oldMsgs[msgOffsets[previous]+k-offsets[src]];
            }
            best=fminf(best,value);
        }
        newMsgs[msgOffsets[e]+j-offsets[dst]]=best;
        minimum=fminf(minimum,best);
    }
    for(size_t m=msgOffsets[e];m<msgOffsets[e+1];++m) newMsgs[m]-=minimum;
}

__global__ void lbpLabels(
    const uint32_t* offsets,const uint32_t* labels,const float* costs,
    const uint32_t* incomingOffsets,const uint32_t* incoming,
    const size_t* msgOffsets,const float* msgs,uint32_t nodes,uint32_t* chosen,float* unary) {
    const uint32_t n=blockIdx.x*blockDim.x+threadIdx.x;
    if(n>=nodes) return;
    float best=FLT_MAX;
    for(uint32_t j=offsets[n];j<offsets[n+1];++j) {
        float value=costs[j];
        for(uint32_t a=incomingOffsets[n];a<incomingOffsets[n+1];++a)
            value+=msgs[msgOffsets[incoming[a]]+j-offsets[n]];
        if(value<best) { best=value; chosen[n]=labels[j]; unary[n]=costs[j]; }
    }
}

__global__ void lbpEnergy(const uint32_t* chosen,const float* unary,
    const uint32_t* sources,const uint32_t* targets,uint32_t nodes,uint32_t edges,float* energy) {
    const uint32_t i=blockIdx.x*blockDim.x+threadIdx.x;
    if(i<nodes) atomicAdd(energy,unary[i]);
    if(i<edges) {
        const uint32_t a=chosen[sources[i]],b=chosen[targets[i]];
        if(a==0 || a!=b) atomicAdd(energy,1000.f);
    }
}

__global__ void csrMultiply(uint32_t n,const int* offsets,const int* columns,
    const float* values,const float* x,float* y) {
    const uint32_t row=blockIdx.x*blockDim.x+threadIdx.x;
    if(row>=n) return;
    float sum=0.f;
    for(int j=offsets[row];j<offsets[row+1];++j) sum+=values[j]*x[columns[j]];
    y[row]=sum;
}

__global__ void vectorDot(uint32_t n,const float* a,const float* b,double* out) {
    __shared__ double sums[256];
    const uint32_t i=blockIdx.x*blockDim.x+threadIdx.x;
    sums[threadIdx.x]=i<n?double(a[i])*b[i]:0.;
    __syncthreads();
    for(unsigned stride=128;stride;stride>>=1) {
        if(threadIdx.x<stride) sums[threadIdx.x]+=sums[threadIdx.x+stride];
        __syncthreads();
    }
    if(threadIdx.x==0) out[blockIdx.x]=sums[0];
}

__global__ void cgUpdate(uint32_t n,float alpha,float beta,
    float* x,float* r,float* p,const float* ap,int phase) {
    const uint32_t i=blockIdx.x*blockDim.x+threadIdx.x;
    if(i>=n) return;
    if(phase==0) { x[i]+=alpha*p[i]; r[i]-=alpha*ap[i]; }
    else p[i]=r[i]+beta*p[i];
}

__global__ void skylineCandidates(const int* skyline,int size,int width,int height,
    unsigned long long* best) {
    const int x=blockIdx.x*blockDim.x+threadIdx.x;
    if(x>=size) return;
    if(x>size-width) return;
    int y=0;
    for(int c=x;c<x+width;++c) y=max(y,skyline[c]);
    if(y<=size-height)
        atomicMin(best,(static_cast<unsigned long long>(static_cast<unsigned>(y))<<32) |
            static_cast<unsigned>(x));
}

__global__ void skylineUpdate(int* skyline,int width,int x,int top) {
    const int i=blockIdx.x*blockDim.x+threadIdx.x;
    if(i<width) skyline[x+i]=top;
}

__global__ void atlasFill(uint8_t* atlas,size_t pixels,uint8_t b,uint8_t g,uint8_t r) {
    const size_t i=(size_t)blockIdx.x*blockDim.x+threadIdx.x;
    if(i>=pixels) return;
    atlas[i*3]=b; atlas[i*3+1]=g; atlas[i*3+2]=r;
}

__global__ void atlasCopy(const uint8_t* patch,uint8_t* atlas,
    uint32_t width,uint32_t height,uint32_t x,uint32_t y,uint32_t size) {
    const size_t i=(size_t)blockIdx.x*blockDim.x+threadIdx.x;
    if(i>=(size_t)width*height) return;
    const size_t dest=((i/width+y)*size+i%width+x)*3;
    for(int c=0;c<3;++c) atlas[dest+c]=patch[i*3+c];
}

__global__ void atlasUV(float* uv,const uint32_t* facePatches,
    const uint32_t* offsets,uint32_t faces,float norm) {
    const size_t i=(size_t)blockIdx.x*blockDim.x+threadIdx.x;
    if(i>=(size_t)faces*3) return;
    const uint32_t patch=facePatches[i/3];
    uv[i*2]=(uv[i*2]+offsets[(size_t)patch*2])*norm;
    uv[i*2+1]=1.f-(uv[i*2+1]+offsets[(size_t)patch*2+1])*norm;
}

__device__ inline float edge(float ax, float ay, float bx, float by, float px, float py) {
    return (px - ax) * (by - ay) - (py - ay) * (bx - ax);
}

__global__ void rasterKernel(
    const float* vertices, const uint32_t* faces, const uint32_t* selected,
    uint32_t selectedCount, const float* p, uint32_t width, uint32_t height,
    unsigned long long* zface) {
    const uint32_t i = blockIdx.x * blockDim.x + threadIdx.x;
    if (i >= selectedCount) return;
    const uint32_t faceID = selected[i];
    const uint32_t* f = faces + faceID * 3u;
    float sx[3], sy[3], sz[3];
    #pragma unroll
    for (int k=0; k<3; ++k) {
        const float* v = vertices + f[k] * 3u;
        const float qx=p[0]*v[0]+p[1]*v[1]+p[2]*v[2]+p[3];
        const float qy=p[4]*v[0]+p[5]*v[1]+p[6]*v[2]+p[7];
        const float qz=p[8]*v[0]+p[9]*v[1]+p[10]*v[2]+p[11];
        if (qz <= 1e-6f) return;
        sx[k]=qx/qz; sy[k]=qy/qz; sz[k]=qz;
        if (sx[k] < 3.f || sy[k] < 3.f || sx[k] >= width-3.f || sy[k] >= height-3.f) return;
    }
    const float a=edge(sx[0],sy[0],sx[1],sy[1],sx[2],sy[2]);
    if (fabsf(a) < 1e-8f) return;
    const int minx=max(0,(int)floorf(fminf(sx[0],fminf(sx[1],sx[2]))));
    const int maxx=min((int)width-1,(int)ceilf(fmaxf(sx[0],fmaxf(sx[1],sx[2]))));
    const int miny=max(0,(int)floorf(fminf(sy[0],fminf(sy[1],sy[2]))));
    const int maxy=min((int)height-1,(int)ceilf(fmaxf(sy[0],fmaxf(sy[1],sy[2]))));
    for (int y=miny; y<=maxy; ++y) for (int x=minx; x<=maxx; ++x) {
        const float px=x+0.5f, py=y+0.5f;
        const float b0=edge(sx[1],sy[1],sx[2],sy[2],px,py)/a;
        const float b1=edge(sx[2],sy[2],sx[0],sy[0],px,py)/a;
        const float b2=1.f-b0-b1;
        if (b0 < 0.f || b1 < 0.f || b2 < 0.f) continue;
        const float z=1.f/(b0/sz[0]+b1/sz[1]+b2/sz[2]);
        const unsigned long long key=(static_cast<unsigned long long>(__float_as_uint(z))<<32)|faceID;
        atomicMin(zface+(size_t)y*width+x,key);
    }
}

}

bool TextureMeshCUDARasterize(
    int device, const float* verticesXYZ, uint32_t vertexCount,
    const uint32_t* facesXYZ, uint32_t faceCount, const uint32_t* selectedFaces,
    uint32_t selectedFaceCount, const double* projection3x4, uint32_t width,
    uint32_t height, uint32_t* faceMap, float* depthMap) {
    if (device < 0 || !selectedFaceCount || !width || !height) {
        fprintf(stderr, "CUDA rasterize rejected input: device=%d selectedFaces=%u width=%u height=%u\n",
                device, selectedFaceCount, width, height);
        return false;
    }
    float hp[12]; for (int i=0;i<12;++i) hp[i]=static_cast<float>(projection3x4[i]);
    float *dv=nullptr,*dp=nullptr; uint32_t *df=nullptr,*ds=nullptr;
    unsigned long long* dz=nullptr; bool result=false;
    const size_t pixels=(size_t)width*height;
    do {
        if (!ok(cudaSetDevice(device))) break;
        if (!ok(cudaMalloc(&dv,(size_t)vertexCount*3*sizeof(float)))) break;
        if (!ok(cudaMalloc(&df,(size_t)faceCount*3*sizeof(uint32_t)))) break;
        if (!ok(cudaMalloc(&ds,(size_t)selectedFaceCount*sizeof(uint32_t)))) break;
        if (!ok(cudaMalloc(&dp,12*sizeof(float)))) break;
        if (!ok(cudaMalloc(&dz,pixels*sizeof(unsigned long long)))) break;
        if (!ok(cudaMemcpy(dv,verticesXYZ,(size_t)vertexCount*3*sizeof(float),cudaMemcpyHostToDevice))) break;
        if (!ok(cudaMemcpy(df,facesXYZ,(size_t)faceCount*3*sizeof(uint32_t),cudaMemcpyHostToDevice))) break;
        if (!ok(cudaMemcpy(ds,selectedFaces,(size_t)selectedFaceCount*sizeof(uint32_t),cudaMemcpyHostToDevice))) break;
        if (!ok(cudaMemcpy(dp,hp,12*sizeof(float),cudaMemcpyHostToDevice))) break;
        if (!ok(cudaMemset(dz,0xff,pixels*sizeof(unsigned long long)))) break;
        rasterKernel<<<(selectedFaceCount+127u)/128u,128>>>(dv,df,ds,selectedFaceCount,dp,width,height,dz);
        if (!ok(cudaGetLastError()) || !ok(cudaDeviceSynchronize())) break;
        std::vector<unsigned long long> packed(pixels);
        if (!ok(cudaMemcpy(packed.data(),dz,pixels*sizeof(unsigned long long),cudaMemcpyDeviceToHost))) break;
        for (size_t i=0;i<pixels;++i) {
            if (packed[i]==~0ull) { faceMap[i]=0xffffffffu; depthMap[i]=0.f; }
            else {
                faceMap[i]=(uint32_t)packed[i];
                const uint32_t bits=(uint32_t)(packed[i]>>32);
                std::memcpy(depthMap+i,&bits,sizeof(float));
            }
        }
        result=true;
    } while(false);
    cudaFree(dv); cudaFree(df); cudaFree(ds); cudaFree(dp); cudaFree(dz);
    return result;
}

bool TextureMeshCUDAAccumulate(
    int device, const uint32_t* faceMap, const float* grad,
    const uint8_t* imageBGR, uint32_t pixelCount, uint32_t faceCount,
    float* quality, uint32_t* area, float* colorBGR) {
    if (device < 0 || pixelCount == 0 || faceCount == 0) return false;
    if (!ok(cudaSetDevice(device))) return false;
    uint32_t *dFaces = nullptr, *dArea = nullptr;
    float *dGrad = nullptr, *dQuality = nullptr, *dColors = nullptr;
    uint8_t *dImage = nullptr;
    const size_t faceBytes = static_cast<size_t>(faceCount);
    const size_t colorBytes = faceBytes * 3u;
    bool result = false;
    do {
        if (!ok(cudaMalloc(&dFaces, pixelCount * sizeof(uint32_t)))) break;
        if (!ok(cudaMalloc(&dGrad, pixelCount * sizeof(float)))) break;
        if (!ok(cudaMalloc(&dImage, pixelCount * 3u * sizeof(uint8_t)))) break;
        if (!ok(cudaMalloc(&dQuality, faceBytes * sizeof(float)))) break;
        if (!ok(cudaMalloc(&dArea, faceBytes * sizeof(uint32_t)))) break;
        if (!ok(cudaMalloc(&dColors, colorBytes * sizeof(float)))) break;
        if (!ok(cudaMemcpy(dFaces, faceMap, pixelCount * sizeof(uint32_t), cudaMemcpyHostToDevice))) break;
        if (!ok(cudaMemcpy(dGrad, grad, pixelCount * sizeof(float), cudaMemcpyHostToDevice))) break;
        if (!ok(cudaMemcpy(dImage, imageBGR, pixelCount * 3u, cudaMemcpyHostToDevice))) break;
        if (!ok(cudaMemset(dQuality, 0, faceBytes * sizeof(float)))) break;
        if (!ok(cudaMemset(dArea, 0, faceBytes * sizeof(uint32_t)))) break;
        if (!ok(cudaMemset(dColors, 0, colorBytes * sizeof(float)))) break;
        accumulateKernel<<<(pixelCount + 255u) / 256u, 256>>>(
            dFaces, dGrad, dImage, pixelCount, faceCount, dQuality, dArea, dColors);
        if (!ok(cudaGetLastError()) || !ok(cudaDeviceSynchronize())) break;
        if (!ok(cudaMemcpy(quality, dQuality, faceBytes * sizeof(float), cudaMemcpyDeviceToHost))) break;
        if (!ok(cudaMemcpy(area, dArea, faceBytes * sizeof(uint32_t), cudaMemcpyDeviceToHost))) break;
        if (!ok(cudaMemcpy(colorBGR, dColors, colorBytes * sizeof(float), cudaMemcpyDeviceToHost))) break;
        result = true;
    } while (false);
    cudaFree(dFaces); cudaFree(dGrad); cudaFree(dImage);
    cudaFree(dQuality); cudaFree(dArea); cudaFree(dColors);
    return result;
}

bool TextureMeshCUDAAtlas(int device,const TextureMeshCUDAPatch* patches,
    uint32_t count,const uint32_t* facePatches,uint32_t faces,float* uv,
    uint32_t size,const uint8_t* empty,uint8_t* atlas) {
    if(device<0 || size<2 || !count || !patches || !empty || !atlas ||
       (faces && (!facePatches || !uv)) || !ok(cudaSetDevice(device))) return false;
    size_t maxPatch=0;
    std::vector<uint32_t> offsets((size_t)count*2);
    for(uint32_t i=0;i<count;++i) {
        const auto& p=patches[i];
        if(p.width>size || p.height>size || p.x>size-p.width || p.y>size-p.height ||
           (p.pixels && p.stride<(size_t)p.width*3)) return false;
        maxPatch=std::max(maxPatch,(size_t)p.width*p.height*3);
        offsets[(size_t)i*2]=p.x;
        offsets[(size_t)i*2+1]=p.y;
    }
    for(uint32_t f=0;f<faces;++f) if(facePatches[f]>=count) return false;
    DeviceArray<uint8_t> dAtlas,dPatch;
    DeviceArray<float> dUV;
    DeviceArray<uint32_t> dFacePatches,dOffsets;
    const size_t pixels=(size_t)size*size,uvCount=(size_t)faces*6;
    if(!dAtlas.allocate(pixels*3) || !dPatch.allocate(maxPatch) ||
       !dUV.upload(uv,uvCount) || !dFacePatches.upload(facePatches,faces) ||
       !dOffsets.upload(offsets.data(),offsets.size())) return false;
    atlasFill<<<(pixels+255)/256,256>>>(dAtlas.p,pixels,empty[0],empty[1],empty[2]);
    if(!ok(cudaGetLastError())) return false;
    for(uint32_t i=0;i<count;++i) {
        const auto& p=patches[i];
        if(!p.pixels || !p.width || !p.height) continue;
        const size_t rowBytes=(size_t)p.width*3;
        if(!ok(cudaMemcpy2D(dPatch.p,rowBytes,p.pixels,p.stride,rowBytes,p.height,cudaMemcpyHostToDevice))) return false;
        atlasCopy<<<((size_t)p.width*p.height+255)/256,256>>>(
            dPatch.p,dAtlas.p,p.width,p.height,p.x,p.y,size);
        if(!ok(cudaGetLastError())) return false;
    }
    if(faces) {
        atlasUV<<<((size_t)faces*3+255)/256,256>>>(
            dUV.p,dFacePatches.p,dOffsets.p,faces,1.f/(size-1));
        if(!ok(cudaGetLastError())) return false;
    }
    if(!ok(cudaDeviceSynchronize())) return false;
    return ok(cudaMemcpy(atlas,dAtlas.p,pixels*3,cudaMemcpyDeviceToHost)) &&
        (!faces || ok(cudaMemcpy(uv,dUV.p,uvCount*sizeof(float),cudaMemcpyDeviceToHost)));
}

bool TextureMeshCUDAPack(int device,uint32_t count,const int* widths,
    const int* heights,int size,int* positions,bool* fits) {
    *fits=false;
    if(device<0 || size<=0 || !ok(cudaSetDevice(device))) return false;
    DeviceArray<int> skyline;
    DeviceArray<unsigned long long> best;
    if(!skyline.allocate(size) || !best.allocate(1) ||
       !ok(cudaMemset(skyline.p,0,(size_t)size*sizeof(int)))) return false;
    std::vector<uint32_t> order(count);
    for(uint32_t i=0;i<count;++i) order[i]=i;
    std::stable_sort(order.begin(),order.end(),[&](uint32_t a,uint32_t b) {
        return heights[a]!=heights[b]?heights[a]>heights[b]:widths[a]>widths[b];
    });
    for(uint32_t i:order) {
        const int w=widths[i],h=heights[i];
        if(w<0 || h<0) return false;
        if(!w || !h) { positions[(size_t)i*2]=0; positions[(size_t)i*2+1]=0; continue; }
        if(w>size || h>size) return true;
        const unsigned long long empty=ULLONG_MAX;
        if(!ok(cudaMemcpy(best.p,&empty,sizeof(empty),cudaMemcpyHostToDevice))) return false;
        skylineCandidates<<<(size+255)/256,256>>>(skyline.p,size,w,h,best.p);
        unsigned long long selected=empty;
        if(!ok(cudaGetLastError()) ||
           !ok(cudaMemcpy(&selected,best.p,sizeof(selected),cudaMemcpyDeviceToHost))) return false;
        if(selected==empty) return true;
        const int x=static_cast<int>(static_cast<unsigned>(selected));
        const int y=static_cast<int>(static_cast<unsigned>(selected>>32));
        positions[(size_t)i*2]=x;
        positions[(size_t)i*2+1]=y;
        skylineUpdate<<<(w+255)/256,256>>>(skyline.p,w,x,y+h);
        if(!ok(cudaGetLastError())) return false;
    }
    if(!ok(cudaDeviceSynchronize())) return false;
    // Validate the placement independently before the atlas is written.
    std::stable_sort(order.begin(),order.end(),[&](uint32_t a,uint32_t b) {
        return positions[(size_t)a*2]<positions[(size_t)b*2];
    });
    for(size_t a=0;a<order.size();++a) {
        const uint32_t i=order[a];
        const int x=positions[(size_t)i*2],y=positions[(size_t)i*2+1];
        if(x<0 || y<0 || x>size-widths[i] || y>size-heights[i]) return false;
        if(!widths[i] || !heights[i]) continue;
        for(size_t b=a+1;b<order.size();++b) {
            const uint32_t j=order[b];
            if(positions[(size_t)j*2]>=x+widths[i]) break;
            if(!widths[j] || !heights[j]) continue;
            const int otherY=positions[(size_t)j*2+1];
            if(otherY<y+heights[i] && y<otherY+heights[j]) return false;
        }
    }
    *fits=true;
    return true;
}

bool TextureMeshCUDAFindContainingPatches(
    int device,uint32_t count,const uint32_t* labels,
    const int* rects,uint32_t* parents) {
    if (device<0 || !count || !labels || !rects || !parents ||
        !ok(cudaSetDevice(device))) return false;
    for (uint32_t i=0;i<count;++i) {
        const int* rect=rects+(size_t)i*4;
        if (rect[2]<0 || rect[3]<0) return false;
    }
    DeviceArray<uint32_t> dLabels,dParents;
    DeviceArray<int> dRects;
    if (!dLabels.upload(labels,count) || !dRects.upload(rects,(size_t)count*4) ||
        !dParents.allocate(count)) return false;
    findContainingPatchesKernel<<<(count+255u)/256u,256>>>(
        dLabels.p,dRects.p,count,dParents.p);
    return ok(cudaGetLastError()) && ok(cudaDeviceSynchronize()) &&
        ok(cudaMemcpy(parents,dParents.p,(size_t)count*sizeof(uint32_t),
            cudaMemcpyDeviceToHost));
}

bool TextureMeshCUDACG(int device,uint32_t n,const int* offsets,
    const int* columns,const float* values,const float* rhs,float* solution) {
    if(!n) return true;
    if(device<0 || !ok(cudaSetDevice(device))) return false;
    DeviceArray<int> dr,dc;
    DeviceArray<float> dv,dx,dp,dResidual,dAp;
    DeviceArray<double> dDots;
    const uint32_t blocks=(n+255u)/256u;
    const size_t nnz=offsets[n];
    if(!dr.upload(offsets,(size_t)n+1) || !dc.upload(columns,nnz) ||
       !dv.upload(values,nnz) || !dx.allocate(n) || !dp.upload(rhs,n) ||
       !dResidual.upload(rhs,n) || !dAp.allocate(n) || !dDots.allocate(blocks) ||
       !ok(cudaMemset(dx.p,0,(size_t)n*sizeof(float)))) return false;
    std::vector<double> partial(blocks);
    auto dot=[&](const float* a,const float* b,double& result) {
        vectorDot<<<blocks,256>>>(n,a,b,dDots.p);
        if(!ok(cudaGetLastError()) ||
           !ok(cudaMemcpy(partial.data(),dDots.p,blocks*sizeof(double),cudaMemcpyDeviceToHost))) return false;
        result=0.;
        for(double value:partial) result+=value;
        return std::isfinite(result);
    };
    double rr;
    if(!dot(dResidual.p,dResidual.p,rr)) return false;
    const double threshold=rr*1e-8;
    bool converged=rr==0.;
    for(unsigned iteration=0;iteration<1000 && !converged;++iteration) {
        csrMultiply<<<blocks,256>>>(n,dr.p,dc.p,dv.p,dp.p,dAp.p);
        if(!ok(cudaGetLastError())) return false;
        double pap;
        if(!dot(dp.p,dAp.p,pap) || pap<=0.) return false;
        cgUpdate<<<blocks,256>>>(n,float(rr/pap),0.f,dx.p,dResidual.p,dp.p,dAp.p,0);
        if(!ok(cudaGetLastError())) return false;
        double next;
        if(!dot(dResidual.p,dResidual.p,next)) return false;
        converged=next<=threshold;
        if(!converged) {
            cgUpdate<<<blocks,256>>>(n,0.f,float(next/rr),dx.p,dResidual.p,dp.p,dAp.p,1);
            if(!ok(cudaGetLastError())) return false;
        }
        rr=next;
    }
    return converged && ok(cudaMemcpy(solution,dx.p,(size_t)n*sizeof(float),cudaMemcpyDeviceToHost));
}

bool TextureMeshCUDALBP(
    int device,const uint32_t* offsets,const uint32_t* labels,const float* costs,
    uint32_t nodes,const uint32_t* sources,const uint32_t* targets,
    const uint32_t* incomingOffsets,const uint32_t* incoming,uint32_t edges,uint32_t* output) {
    if(device<0 || !nodes || !ok(cudaSetDevice(device))) return false;
    std::vector<size_t> messageOffsets((size_t)edges+1,0);
    for(uint32_t e=0;e<edges;++e)
        messageOffsets[e+1]=messageOffsets[e]+offsets[targets[e]+1]-offsets[targets[e]];
    DeviceArray<uint32_t> dOffsets,dLabels,dSources,dTargets,dIncomingOffsets,dIncoming,dChosen;
    DeviceArray<size_t> dMessageOffsets;
    DeviceArray<float> dCosts,dOld,dNew,dUnary,dEnergy;
    const size_t count=offsets[nodes],messages=messageOffsets.back();
    if(!dOffsets.upload(offsets,(size_t)nodes+1) || !dLabels.upload(labels,count) ||
       !dCosts.upload(costs,count) || !dSources.upload(sources,edges) ||
       !dTargets.upload(targets,edges) || !dIncomingOffsets.upload(incomingOffsets,(size_t)nodes+1) ||
       !dIncoming.upload(incoming,edges) || !dMessageOffsets.upload(messageOffsets.data(),messageOffsets.size()) ||
       !dChosen.allocate(nodes) || !dOld.allocate(messages) || !dNew.allocate(messages) ||
       !dUnary.allocate(nodes) || !dEnergy.allocate(1) ||
       !ok(cudaMemset(dOld.p,0,messages*sizeof(float)))) return false;
    float last=0.f;
    unsigned increases=0,totalIncreases=0;
    for(unsigned iteration=0;iteration<=101;++iteration) {
        if(iteration && edges) {
            lbpMessages<<<(edges+127u)/128u,128>>>(dOffsets.p,dLabels.p,dCosts.p,
                dSources.p,dTargets.p,dIncomingOffsets.p,dIncoming.p,dMessageOffsets.p,
                dOld.p,dNew.p,edges);
            if(!ok(cudaGetLastError())) return false;
            std::swap(dOld.p,dNew.p);
        }
        lbpLabels<<<(nodes+255u)/256u,256>>>(dOffsets.p,dLabels.p,dCosts.p,
            dIncomingOffsets.p,dIncoming.p,dMessageOffsets.p,dOld.p,nodes,dChosen.p,dUnary.p);
        if(!ok(cudaGetLastError()) || !ok(cudaMemset(dEnergy.p,0,sizeof(float)))) return false;
        lbpEnergy<<<(std::max(nodes,edges)+255u)/256u,256>>>(dChosen.p,dUnary.p,
            dSources.p,dTargets.p,nodes,edges,dEnergy.p);
        float energy=0.f;
        if(!ok(cudaGetLastError()) || !ok(cudaMemcpy(&energy,dEnergy.p,sizeof(float),cudaMemcpyDeviceToHost)) ||
            !std::isfinite(energy)) return false;
        if(iteration) {
            const float diff=last-energy;
            if(iteration>100 || diff==0.f) break;
            if(diff<0.f) { ++totalIncreases; if(++increases>3) break; }
            else { if(totalIncreases>5) break; increases=0; }
        }
        last=energy;
    }
    return ok(cudaMemcpy(output,dChosen.p,(size_t)nodes*sizeof(uint32_t),cudaMemcpyDeviceToHost));
}

bool TextureMeshCUDAPoisson(
    int device, const float* sourceBGR, float* destinationBGR,
    const uint8_t* mask, uint32_t width, uint32_t height, float bias,
    uint32_t iterations, float tolerance) {
    const size_t pixels=(size_t)width*height, imageBytes=pixels*3u*sizeof(float);
    float *ds=nullptr,*db=nullptr,*da=nullptr,*dc=nullptr,*dd=nullptr;
    uint8_t* dm=nullptr; bool result=false;
    do {
        if (device < 0 || width < 2u || height < 2u || !iterations ||
            pixels>UINT32_MAX || !std::isfinite(bias) || !std::isfinite(tolerance) || tolerance<=0.f ||
            !sourceBGR || !destinationBGR || !mask || !ok(cudaSetDevice(device))) break;
        if (!ok(cudaMalloc(&ds,imageBytes)) || !ok(cudaMalloc(&db,imageBytes)) ||
            !ok(cudaMalloc(&da,imageBytes)) || !ok(cudaMalloc(&dc,imageBytes)) ||
            !ok(cudaMalloc(&dm,pixels)) || !ok(cudaMalloc(&dd,sizeof(float)))) break;
        if (!ok(cudaMemcpy(ds,sourceBGR,imageBytes,cudaMemcpyHostToDevice)) ||
            !ok(cudaMemcpy(db,destinationBGR,imageBytes,cudaMemcpyHostToDevice)) ||
            !ok(cudaMemcpy(da,destinationBGR,imageBytes,cudaMemcpyHostToDevice)) ||
            !ok(cudaMemcpy(dm,mask,pixels,cudaMemcpyHostToDevice))) break;
        for (uint32_t iter=0;iter<iterations;++iter) {
            if (!ok(cudaMemset(dd,0,sizeof(float)))) break;
            poissonKernel<<<(pixels+255u)/256u,256>>>(ds,db,dm,da,dc,width,height,bias,dd);
            if (!ok(cudaGetLastError()) || !ok(cudaDeviceSynchronize())) break;
            float delta=0.f;
            if (!ok(cudaMemcpy(&delta,dd,sizeof(float),cudaMemcpyDeviceToHost))) break;
            if (!std::isfinite(delta)) break;
            std::swap(da,dc);
            if (delta<tolerance) { result=true; break; }
        }
        if (result && !ok(cudaMemcpy(destinationBGR,da,imageBytes,cudaMemcpyDeviceToHost))) result=false;
    } while(false);
    cudaFree(ds); cudaFree(db); cudaFree(da); cudaFree(dc); cudaFree(dm); cudaFree(dd);
    return result;
}

bool TextureMeshCUDABatchPoisson(
    int device, const float* sourceBGR, const float* boundaryBGR,
    const uint8_t* masks, const uint32_t* pixelPatches,
    const uint64_t* patchOffsets, const uint32_t* patchWidths,
    const uint32_t* patchHeights, uint32_t patchCount, uint64_t pixelCount,
    float bias, uint32_t iterations, float tolerance, uint8_t* outputBGR) {
    if (device<0 || !sourceBGR || !boundaryBGR || !masks || !pixelPatches ||
        !patchOffsets || !patchWidths || !patchHeights || !outputBGR ||
        !patchCount || !pixelCount || !iterations || pixelCount>UINT32_MAX ||
        !std::isfinite(bias) || !std::isfinite(tolerance) || tolerance<=0.f ||
        !ok(cudaSetDevice(device))) return false;
    const size_t imageValues=(size_t)pixelCount*3u;
    DeviceArray<float> ds,db,da,dc,dd;
    DeviceArray<uint8_t> dm,dout;
    DeviceArray<uint32_t> dpi,dw,dh;
    DeviceArray<uint64_t> doff;
    if (!ds.upload(sourceBGR,imageValues) || !db.upload(boundaryBGR,imageValues) ||
        !da.upload(boundaryBGR,imageValues) || !dc.allocate(imageValues) ||
        !dm.upload(masks,(size_t)pixelCount) ||
        !dpi.upload(pixelPatches,(size_t)pixelCount) ||
        !doff.upload(patchOffsets,patchCount) || !dw.upload(patchWidths,patchCount) ||
        !dh.upload(patchHeights,patchCount) || !dd.allocate(1) ||
        !dout.allocate(imageValues)) return false;
    const uint32_t blocks=(uint32_t)((pixelCount+255u)/256u);
    bool converged=false;
    for (uint32_t iter=0;iter<iterations;++iter) {
        if (!ok(cudaMemset(dd.p,0,sizeof(float)))) return false;
        batchPoissonKernel<<<blocks,256>>>(ds.p,db.p,dm.p,dpi.p,doff.p,dw.p,dh.p,
            da.p,dc.p,pixelCount,bias,dd.p);
        if (!ok(cudaGetLastError())) return false;
        std::swap(da.p,dc.p);
        if ((iter&31u)==31u || iter+1u==iterations) {
            float delta=0.f;
            if (!ok(cudaMemcpy(&delta,dd.p,sizeof(float),cudaMemcpyDeviceToHost)) ||
                !std::isfinite(delta)) return false;
            if (delta<tolerance) { converged=true; break; }
        }
    }
    if (!converged) return false;
    floatToMaskedBGR8<<<blocks,256>>>(da.p,dm.p,pixelCount,dout.p);
    return ok(cudaGetLastError()) && ok(cudaMemcpy(outputBGR,dout.p,
        imageValues*sizeof(uint8_t),cudaMemcpyDeviceToHost));
}
}
