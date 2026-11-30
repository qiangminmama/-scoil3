// GPU dense-point reconstruction: oriented-point SDF + Surface Nets.
// This is a replacement for the CPU CGAL/graph-cut path, not a CUDA port of it.
#include <cuda_runtime.h>
#include <algorithm>
#include <cstdlib>
#include <cmath>
#include <cstdint>
#include <cstdio>
#include <cstring>
#include <fstream>
#include <iostream>
#include <string>
#include <vector>

struct Point { float x, y, z, nx, ny, nz; };

static bool readPLY(const char* path, std::vector<Point>& points) {
    std::ifstream in(path, std::ios::binary);
    if (!in) return false;
    std::string line;
    size_t count = 0;
    while (std::getline(in, line)) {
        if (line.rfind("element vertex ", 0) == 0) count = std::stoull(line.substr(15));
        if (line == "end_header") break;
    }
    if (!count) return false;
    // OpenMVS dense PLY: float x,y,z; uchar r,g,b; float nx,ny,nz = 27 bytes.
    std::vector<char> raw(count * 27);
    in.read(raw.data(), raw.size());
    if ((size_t)in.gcount() != raw.size()) return false;
    points.resize(count);
    for (size_t i = 0; i < count; ++i) {
        const char* p = raw.data() + i * 27;
        std::memcpy(&points[i].x, p + 0, 4);
        std::memcpy(&points[i].y, p + 4, 4);
        std::memcpy(&points[i].z, p + 8, 4);
        std::memcpy(&points[i].nx, p + 15, 4);
        std::memcpy(&points[i].ny, p + 19, 4);
        std::memcpy(&points[i].nz, p + 23, 4);
    }
    return true;
}

__global__ void splatSDF(const Point* __restrict__ pts, uint32_t n,
                         float ox, float oy, float oz, float voxel,
                         int nx, int ny, int nz,
                         float* __restrict__ sdf, float* __restrict__ weight) {
    uint32_t i = blockIdx.x * blockDim.x + threadIdx.x;
    if (i >= n) return;
    Point p = pts[i];
    float nl = sqrtf(p.nx * p.nx + p.ny * p.ny + p.nz * p.nz);
    if (!(nl > 1e-8f) || !isfinite(nl)) return;
    p.nx /= nl; p.ny /= nl; p.nz /= nl;
    int cx = (int)floorf((p.x - ox) / voxel);
    int cy = (int)floorf((p.y - oy) / voxel);
    int cz = (int)floorf((p.z - oz) / voxel);
    for (int dz = -1; dz <= 1; ++dz)
    for (int dy = -1; dy <= 1; ++dy)
    for (int dx = -1; dx <= 1; ++dx) {
        int x = cx + dx, y = cy + dy, z = cz + dz;
        if (x < 0 || y < 0 || z < 0 || x >= nx || y >= ny || z >= nz) continue;
        float wx = ox + (x + 0.5f) * voxel;
        float wy = oy + (y + 0.5f) * voxel;
        float wz = oz + (z + 0.5f) * voxel;
        float d = ((wx - p.x) * p.nx + (wy - p.y) * p.ny + (wz - p.z) * p.nz) / voxel;
        float w = expf(-d * d);
        if (w < 1e-4f) continue;
        size_t idx = (size_t)x + (size_t)nx * ((size_t)y + (size_t)ny * (size_t)z);
        atomicAdd(&sdf[idx], d * w);
        atomicAdd(&weight[idx], w);
    }
}

__global__ void normalizeSDF(float* sdf, const float* weight, size_t count) {
    size_t i = blockIdx.x * blockDim.x + threadIdx.x;
    if (i >= count) return;
    sdf[i] = weight[i] > 1e-6f ? sdf[i] / weight[i] : 1.0f;
}

static __device__ float corner(const float* sdf, int x, int y, int z,
                               int nx, int ny) {
    return sdf[(size_t)x + (size_t)nx * ((size_t)y + (size_t)ny * (size_t)z)];
}

// One Surface Nets vertex per sign-changing cell.
__global__ void surfaceVertices(const float* __restrict__ sdf,
                                int nx, int ny, int nz,
                                float ox, float oy, float oz, float voxel,
                                uint32_t* __restrict__ cellVertex,
                                float* __restrict__ outVertices,
                                uint32_t* __restrict__ vertexCount,
                                uint32_t maxVerts) {
    int x = blockIdx.x * blockDim.x + threadIdx.x;
    int y = blockIdx.y * blockDim.y + threadIdx.y;
    int z = blockIdx.z * blockDim.z + threadIdx.z;
    if (x >= nx - 1 || y >= ny - 1 || z >= nz - 1) return;
    int cx = nx - 1, cy = ny - 1;
    uint32_t cell = (uint32_t)x + (uint32_t)cx * ((uint32_t)y + (uint32_t)cy * (uint32_t)z);
    float v[8];
    v[0] = corner(sdf, x, y, z, nx, ny);
    v[1] = corner(sdf, x+1, y, z, nx, ny);
    v[2] = corner(sdf, x+1, y+1, z, nx, ny);
    v[3] = corner(sdf, x, y+1, z, nx, ny);
    v[4] = corner(sdf, x, y, z+1, nx, ny);
    v[5] = corner(sdf, x+1, y, z+1, nx, ny);
    v[6] = corner(sdf, x+1, y+1, z+1, nx, ny);
    v[7] = corner(sdf, x, y+1, z+1, nx, ny);
    int neg = 0;
    for (int i = 0; i < 8; ++i) neg += v[i] < 0.0f;
    if (neg == 0 || neg == 8) return;
    const int E[12][2] = {{0,1},{1,2},{2,3},{3,0},{4,5},{5,6},{6,7},{7,4},
                          {0,4},{1,5},{2,6},{3,7}};
    float sx = 0, sy = 0, sz = 0;
    int hits = 0;
    for (int e = 0; e < 12; ++e) {
        int a = E[e][0], b = E[e][1];
        if ((v[a] < 0.0f) == (v[b] < 0.0f)) continue;
        float t = v[a] / (v[a] - v[b]);
        int ax = (a & 1), ay = (a >> 1) & 1, az = (a >> 2) & 1;
        int bx = (b & 1), by = (b >> 1) & 1, bz = (b >> 2) & 1;
        sx += ax + t * (bx - ax);
        sy += ay + t * (by - ay);
        sz += az + t * (bz - az);
        ++hits;
    }
    if (!hits) return;
    uint32_t slot = atomicAdd(vertexCount, 1u);
    if (slot >= maxVerts) return;  // overflow: counted in vertexCount, not stored
    cellVertex[cell] = slot;
    outVertices[slot * 3 + 0] = ox + (x + sx / hits) * voxel;
    outVertices[slot * 3 + 1] = oy + (y + sy / hits) * voxel;
    outVertices[slot * 3 + 2] = oz + (z + sz / hits) * voxel;
}

__device__ void quad(uint32_t* out, uint32_t& tri, uint32_t maxTris, uint32_t a, uint32_t b,
                     uint32_t c, uint32_t d, bool flip) {
    if (tri + 2 > maxTris) return;  // overflow: clamp instead of writing OOB
    if (flip) { uint32_t t = b; b = d; d = t; }
    uint32_t base = atomicAdd(&tri, 2u);
    uint32_t* p = out + (size_t)base * 3;
    p[0] = a; p[1] = b; p[2] = c;
    p += 3;
    p[0] = a; p[1] = c; p[2] = d;
}

__global__ void surfaceFaces(const float* __restrict__ sdf,
                             int nx, int ny, int nz,
                             const uint32_t* __restrict__ cellVertex,
                             uint32_t* __restrict__ outFaces,
                             uint32_t* __restrict__ triCount,
                             uint32_t maxTris) {
    int x = blockIdx.x * blockDim.x + threadIdx.x;
    int y = blockIdx.y * blockDim.y + threadIdx.y;
    int z = blockIdx.z * blockDim.z + threadIdx.z;
    if (x >= nx - 1 || y >= ny - 1 || z >= nz - 1) return;
    int cx = nx - 1, cy = ny - 1;
    auto cellID = [&](int xx, int yy, int zz) {
        return (uint32_t)xx + (uint32_t)cx * ((uint32_t)yy + (uint32_t)cy * (uint32_t)zz);
    };
    float v000 = corner(sdf, x, y, z, nx, ny);
    // X edge
    if (x + 1 < nx && y > 0 && z > 0) {
        float v100 = corner(sdf, x+1, y, z, nx, ny);
        if ((v000 < 0) != (v100 < 0)) {
            uint32_t a = cellVertex[cellID(x, y-1, z-1)];
            uint32_t b = cellVertex[cellID(x, y, z-1)];
            uint32_t c = cellVertex[cellID(x, y, z)];
            uint32_t d = cellVertex[cellID(x, y-1, z)];
            if (a != 0xffffffffu && b != 0xffffffffu && c != 0xffffffffu && d != 0xffffffffu)
                quad(outFaces, *triCount, maxTris, a, b, c, d, v000 < 0);
        }
    }
    // Y edge
    if (y + 1 < ny && x > 0 && z > 0) {
        float v010 = corner(sdf, x, y+1, z, nx, ny);
        if ((v000 < 0) != (v010 < 0)) {
            uint32_t a = cellVertex[cellID(x-1, y, z-1)];
            uint32_t b = cellVertex[cellID(x, y, z-1)];
            uint32_t c = cellVertex[cellID(x, y, z)];
            uint32_t d = cellVertex[cellID(x-1, y, z)];
            if (a != 0xffffffffu && b != 0xffffffffu && c != 0xffffffffu && d != 0xffffffffu)
                quad(outFaces, *triCount, maxTris, a, b, c, d, v000 >= 0);
        }
    }
    // Z edge
    if (z + 1 < nz && x > 0 && y > 0) {
        float v001 = corner(sdf, x, y, z+1, nx, ny);
        if ((v000 < 0) != (v001 < 0)) {
            uint32_t a = cellVertex[cellID(x-1, y-1, z)];
            uint32_t b = cellVertex[cellID(x, y-1, z)];
            uint32_t c = cellVertex[cellID(x, y, z)];
            uint32_t d = cellVertex[cellID(x-1, y, z)];
            if (a != 0xffffffffu && b != 0xffffffffu && c != 0xffffffffu && d != 0xffffffffu)
                quad(outFaces, *triCount, maxTris, a, b, c, d, v000 < 0);
        }
    }
}

static bool writePLY(const char* path, const std::vector<float>& verts,
                     const std::vector<uint32_t>& faces, size_t vcount, size_t tcount) {
    std::ofstream out(path, std::ios::binary);
    if (!out) return false;
    out << "ply\nformat binary_little_endian 1.0\n"
        << "element vertex " << vcount << "\n"
        << "property float x\nproperty float y\nproperty float z\n"
        << "element face " << tcount << "\n"
        << "property list uchar uint vertex_indices\nend_header\n";
    out.write(reinterpret_cast<const char*>(verts.data()), vcount * 3 * sizeof(float));
    for (size_t i = 0; i < tcount; ++i) {
        unsigned char n = 3;
        out.write(reinterpret_cast<const char*>(&n), 1);
        out.write(reinterpret_cast<const char*>(faces.data() + i * 3), 3 * sizeof(uint32_t));
    }
    return true;
}

int main(int argc, char** argv) {
    if (argc < 3) {
        std::cerr << "usage: gpu_reconstruct dense.ply out.ply [resolution]\n";
        return 2;
    }
    int res = argc > 3 ? std::max(64, std::atoi(argv[3])) : 384;
    std::vector<Point> points;
    if (!readPLY(argv[1], points) || points.empty()) {
        std::cerr << "failed to read points\n";
        return 1;
    }
    float mn[3] = {1e30f, 1e30f, 1e30f}, mx[3] = {-1e30f, -1e30f, -1e30f};
    for (const auto& p : points) {
        mn[0] = std::min(mn[0], p.x); mx[0] = std::max(mx[0], p.x);
        mn[1] = std::min(mn[1], p.y); mx[1] = std::max(mx[1], p.y);
        mn[2] = std::min(mn[2], p.z); mx[2] = std::max(mx[2], p.z);
    }
    float extent = std::max({mx[0]-mn[0], mx[1]-mn[1], mx[2]-mn[2]});
    float voxel = extent / (res - 4);
    int nx = std::max(8, (int)std::ceil((mx[0]-mn[0]) / voxel) + 4);
    int ny = std::max(8, (int)std::ceil((mx[1]-mn[1]) / voxel) + 4);
    int nz = std::max(8, (int)std::ceil((mx[2]-mn[2]) / voxel) + 4);
    float ox = mn[0] - voxel, oy = mn[1] - voxel, oz = mn[2] - voxel;
    size_t cells = (size_t)nx * ny * nz;
    size_t cellCount = (size_t)(nx-1) * (ny-1) * (nz-1);
    std::cerr << "points=" << points.size() << " grid=" << nx << "x" << ny << "x" << nz
              << " voxel=" << voxel << "\n";

    Point* dPoints = nullptr;
    float *dSdf = nullptr, *dWeight = nullptr;
    uint32_t *dCellVertex = nullptr, *dVertexCount = nullptr, *dTriCount = nullptr;
    float* dVertices = nullptr;
    uint32_t* dFaces = nullptr;
    // preallocate for the realistic surface size instead of the theoretical
    // cell count (72B/cell would be tens of GB at high resolutions); kernels
    // clamp writes at these caps and any overflow is reported
    size_t maxVerts = std::min<size_t>(cellCount, (size_t)8000000);
    size_t maxTris = std::min<size_t>(cellCount * 6, (size_t)24000000);
    cudaError_t err;
    #define CUDA_CHECK(call) do { err = (call); if (err != cudaSuccess) { \
        std::cerr << "CUDA error: " << cudaGetErrorString(err) << " at " << #call << "\n"; \
        return 1; } } while (0)
    CUDA_CHECK(cudaMalloc(&dPoints, points.size() * sizeof(Point)));
    CUDA_CHECK(cudaMalloc(&dSdf, cells * sizeof(float)));
    CUDA_CHECK(cudaMalloc(&dWeight, cells * sizeof(float)));
    CUDA_CHECK(cudaMalloc(&dCellVertex, cellCount * sizeof(uint32_t)));
    CUDA_CHECK(cudaMalloc(&dVertexCount, sizeof(uint32_t)));
    CUDA_CHECK(cudaMalloc(&dTriCount, sizeof(uint32_t)));
    CUDA_CHECK(cudaMalloc(&dVertices, maxVerts * 3 * sizeof(float)));
    CUDA_CHECK(cudaMalloc(&dFaces, maxTris * 3 * sizeof(uint32_t)));
    CUDA_CHECK(cudaMemcpy(dPoints, points.data(), points.size() * sizeof(Point), cudaMemcpyHostToDevice));
    CUDA_CHECK(cudaMemset(dSdf, 0, cells * sizeof(float)));
    CUDA_CHECK(cudaMemset(dWeight, 0, cells * sizeof(float)));
    CUDA_CHECK(cudaMemset(dCellVertex, 0xff, cellCount * sizeof(uint32_t)));
    CUDA_CHECK(cudaMemset(dVertexCount, 0, sizeof(uint32_t)));
    CUDA_CHECK(cudaMemset(dTriCount, 0, sizeof(uint32_t)));

    int threads = 256;
    splatSDF<<<(points.size()+threads-1)/threads, threads>>>(
        dPoints, points.size(), ox, oy, oz, voxel, nx, ny, nz, dSdf, dWeight);
    normalizeSDF<<<(cells+threads-1)/threads, threads>>>(dSdf, dWeight, cells);

    dim3 block(8,8,8);
    dim3 grid((nx-1+7)/8, (ny-1+7)/8, (nz-1+7)/8);
    surfaceVertices<<<grid, block>>>(dSdf, nx, ny, nz, ox, oy, oz, voxel,
                                     dCellVertex, dVertices, dVertexCount, (uint32_t)maxVerts);
    surfaceFaces<<<grid, block>>>(dSdf, nx, ny, nz, dCellVertex, dFaces, dTriCount, (uint32_t)maxTris);
    uint32_t vcount = 0, tcount = 0;
    CUDA_CHECK(cudaMemcpy(&vcount, dVertexCount, sizeof(uint32_t), cudaMemcpyDeviceToHost));
    CUDA_CHECK(cudaMemcpy(&tcount, dTriCount, sizeof(uint32_t), cudaMemcpyDeviceToHost));
    if (vcount > maxVerts || tcount > maxTris) {
        std::cerr << "warning: buffer cap hit (verts=" << vcount << "/" << maxVerts
                  << " tris=" << tcount << "/" << maxTris << "); output truncated to cap\n";
        vcount = std::min<uint32_t>(vcount, (uint32_t)maxVerts);
        tcount = std::min<uint32_t>(tcount, (uint32_t)maxTris);
    }
    std::vector<float> verts((size_t)vcount * 3);
    std::vector<uint32_t> tris((size_t)tcount * 3);
    cudaMemcpy(verts.data(), dVertices, verts.size() * sizeof(float), cudaMemcpyDeviceToHost);
    cudaMemcpy(tris.data(), dFaces, tris.size() * sizeof(uint32_t), cudaMemcpyDeviceToHost);
    std::cerr << "vertices=" << vcount << " triangles=" << tcount << "\n";
    bool ok = writePLY(argv[2], verts, tris, vcount, tcount);
    cudaFree(dPoints); cudaFree(dSdf); cudaFree(dWeight); cudaFree(dCellVertex);
    cudaFree(dVertexCount); cudaFree(dTriCount); cudaFree(dVertices); cudaFree(dFaces);
    return ok ? 0 : 1;
}
