#include "TextureMeshCUDA.h"
#include <cmath>
#include <cstdio>
#include <vector>

int main() {
    const int row[]={0,2,4}, col[]={0,1,0,1};
    const float values[]={4,1,1,3}, rhs[]={1,2};
    float x[2]={};
    if(!MVS::TextureMeshCUDACG(0,2,row,col,values,rhs,x) ||
       std::fabs(x[0]-1.f/11.f)>1e-5f || std::fabs(x[1]-7.f/11.f)>1e-5f) return 1;
    const uint32_t offsets[]={0,3,6}, labels[]={0,1,2,0,1,2};
    const float costs[]={1000,0,500,1000,0,500};
    const uint32_t sources[]={0,1},targets[]={1,0},incomingOffsets[]={0,1,2},incoming[]={1,0};
    uint32_t chosen[2]={};
    if(!MVS::TextureMeshCUDALBP(0,offsets,labels,costs,2,sources,targets,incomingOffsets,incoming,2,chosen) ||
       chosen[0]!=1 || chosen[1]!=1) return 2;
    std::vector<float> src(5*5*3,0.f),dst(5*5*3,1.f);
    std::vector<uint8_t> mask(25,128);
    for(int y=1;y<4;++y) for(int x=1;x<4;++x) {
        mask[y*5+x]=255;
        for(int c=0;c<3;++c) dst[(y*5+x)*3+c]=0.f;
    }
    if(!MVS::TextureMeshCUDAPoisson(0,src.data(),dst.data(),mask.data(),5,5,1,2000,1e-6f)) return 3;
    for(float value:dst) if(!std::isfinite(value) || std::fabs(value-1.f)>1e-5f) return 4;
    const int widths[]={4,4,2},heights[]={4,4,2};
    int positions[6]={};
    bool fits=false;
    if(!MVS::TextureMeshCUDAPack(0,3,widths,heights,8,positions,&fits) || !fits) return 5;
    for(int i=0;i<3;++i) for(int j=i+1;j<3;++j)
        if(positions[i*2]<positions[j*2]+widths[j] && positions[j*2]<positions[i*2]+widths[i] &&
           positions[i*2+1]<positions[j*2+1]+heights[j] && positions[j*2+1]<positions[i*2+1]+heights[i]) return 6;
    if(!MVS::TextureMeshCUDAPack(0,3,widths,heights,3,positions,&fits) || fits) return 7;
    const uint8_t source[]={1,2,3,4,5,6,99,99,99,7,8,9,10,11,12,99,99,99};
    const MVS::TextureMeshCUDAPatch patches[]={{source,9,2,2,1,1},{nullptr,0,1,1,0,0}};
    const uint32_t facePatches[]={0,1};
    float uv[]={0,0,1,0,0,1,0,0,0,0,0,0};
    const uint8_t background[]={20,30,40};
    uint8_t atlas[4*4*3]={};
    if(!MVS::TextureMeshCUDAAtlas(0,patches,2,facePatches,2,uv,4,background,atlas)) return 8;
    for(int y=0;y<4;++y) for(int x=0;x<4;++x) for(int c=0;c<3;++c) {
        const uint8_t expected=(x>=1 && x<=2 && y>=1 && y<=2)?
            source[(y-1)*9+(x-1)*3+c]:background[c];
        if(atlas[(y*4+x)*3+c]!=expected) return 9;
    }
    const float expectedUV[]={1.f/3,2.f/3,2.f/3,2.f/3,1.f/3,1.f/3,0,1,0,1,0,1};
    for(int i=0;i<12;++i) if(std::fabs(uv[i]-expectedUV[i])>1e-6f) return 10;
    const uint32_t invalidFaces[]={2,1};
    if(MVS::TextureMeshCUDAAtlas(0,patches,2,invalidFaces,2,uv,4,background,atlas)) return 11;
    std::puts("PASS: CUDA CG, LBP, Poisson, packing, strided atlas copy, empty patch, UV, invalid ownership");
    return 0;
}
