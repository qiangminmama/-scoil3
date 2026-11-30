/*
 * MeshCompactionCUDA.cu
 *
 * GPU-side finalization for the refined mesh: remove invalid/degenerate
 * triangles, compact faces, mark unreferenced vertices, compact vertices and
 * remap face indices. This deliberately operates on flat arrays only; the
 * CPU writes the compacted arrays back into Mesh and rebuilds adjacency.
 */

#include "Common.h"
#include "Mesh.h"
#include "MeshCompactionCUDA.h"

#ifdef _USE_CUDA

#include <cuda_runtime.h>
#include <thrust/device_ptr.h>
#include <thrust/scan.h>
#include <cstdio>

using namespace MVS;

namespace {
bool g_cudaFinalize = true;

__global__ void markFaces(const uint32_t* __restrict__ faces,
                          const float* __restrict__ vertices,
                          uint32_t faceCount, uint32_t vertexCount,
                          uint32_t* __restrict__ valid)
{
    const uint32_t i = blockIdx.x * blockDim.x + threadIdx.x;
    if (i >= faceCount)
        return;
    const uint32_t a = faces[i * 3 + 0];
    const uint32_t b = faces[i * 3 + 1];
    const uint32_t c = faces[i * 3 + 2];
    bool ok = a < vertexCount && b < vertexCount && c < vertexCount;
    ok = ok && a != b && b != c && a != c;
    if (ok) {
        const float* pa = vertices + a * 3;
        const float* pb = vertices + b * 3;
        const float* pc = vertices + c * 3;
        const float ux = pb[0] - pa[0], uy = pb[1] - pa[1], uz = pb[2] - pa[2];
        const float vx = pc[0] - pa[0], vy = pc[1] - pa[1], vz = pc[2] - pa[2];
        const float nx = uy * vz - uz * vy;
        const float ny = uz * vx - ux * vz;
        const float nz = ux * vy - uy * vx;
        ok = (nx * nx + ny * ny + nz * nz) > 1e-20f;
    }
    valid[i] = ok ? 1 : 0;
}

__global__ void compactFaces(const uint32_t* __restrict__ input,
                             const uint32_t* __restrict__ offsets,
                             const uint32_t* __restrict__ valid,
                             uint32_t faceCount,
                             uint32_t* __restrict__ output)
{
    const uint32_t i = blockIdx.x * blockDim.x + threadIdx.x;
    if (i < faceCount && valid[i]) {
        const uint32_t o = offsets[i] * 3;
        output[o + 0] = input[i * 3 + 0];
        output[o + 1] = input[i * 3 + 1];
        output[o + 2] = input[i * 3 + 2];
    }
}

__global__ void markVertices(const uint32_t* __restrict__ faces,
                             uint32_t faceCount, uint32_t vertexCount,
                             uint32_t* __restrict__ referenced)
{
    const uint32_t i = blockIdx.x * blockDim.x + threadIdx.x;
    if (i >= faceCount)
        return;
    const uint32_t a = faces[i * 3 + 0];
    const uint32_t b = faces[i * 3 + 1];
    const uint32_t c = faces[i * 3 + 2];
    if (a < vertexCount) atomicOr(&referenced[a], 1u);
    if (b < vertexCount) atomicOr(&referenced[b], 1u);
    if (c < vertexCount) atomicOr(&referenced[c], 1u);
}

__global__ void compactVertices(const float* __restrict__ input,
                                const uint32_t* __restrict__ offsets,
                                const uint32_t* __restrict__ referenced,
                                uint32_t vertexCount,
                                float* __restrict__ output)
{
    const uint32_t i = blockIdx.x * blockDim.x + threadIdx.x;
    if (i < vertexCount && referenced[i]) {
        const uint32_t o = offsets[i] * 3;
        output[o + 0] = input[i * 3 + 0];
        output[o + 1] = input[i * 3 + 1];
        output[o + 2] = input[i * 3 + 2];
    }
}

__global__ void compactNormals(const float* __restrict__ input,
                               const uint32_t* __restrict__ offsets,
                               const uint32_t* __restrict__ referenced,
                               uint32_t vertexCount,
                               float* __restrict__ output)
{
    const uint32_t i = blockIdx.x * blockDim.x + threadIdx.x;
    if (i < vertexCount && referenced[i]) {
        const uint32_t o = offsets[i] * 3;
        output[o + 0] = input[i * 3 + 0];
        output[o + 1] = input[i * 3 + 1];
        output[o + 2] = input[i * 3 + 2];
    }
}

__global__ void remapFaces(uint32_t* __restrict__ faces,
                           const uint32_t* __restrict__ vertexOffsets,
                           const uint32_t* __restrict__ referenced,
                           uint32_t faceCount)
{
    const uint32_t i = blockIdx.x * blockDim.x + threadIdx.x;
    if (i >= faceCount)
        return;
    uint32_t* f = faces + i * 3;
    f[0] = vertexOffsets[f[0]];
    f[1] = vertexOffsets[f[1]];
    f[2] = vertexOffsets[f[2]];
}

inline int blocks(uint32_t n) { return (int)((n + 255u) / 256u); }

} // namespace

void MVS::SetCudaFinalize(bool enabled) { g_cudaFinalize = enabled; }
bool MVS::CudaFinalizeEnabled() { return g_cudaFinalize; }

bool MVS::GpuCompactMesh(MVS::Mesh& mesh)
{
    const uint32_t nv = (uint32_t)mesh.vertices.GetSize();
    const uint32_t nf = (uint32_t)mesh.faces.GetSize();
    if (nv == 0 || nf == 0)
        return false;

    uint32_t* dValidFaces = nullptr;
    uint32_t* dFaceOffsets = nullptr;
    uint32_t* dVertexFlags = nullptr;
    uint32_t* dVertexOffsets = nullptr;
    uint32_t* dFacesIn = nullptr;
    uint32_t* dFacesOut = nullptr;
    float* dVerticesIn = nullptr;
    float* dVerticesOut = nullptr;
    float* dNormalsIn = nullptr;
    float* dNormalsOut = nullptr;
    bool ok = false;

    do {
        if (cudaMalloc(&dValidFaces, nf * sizeof(uint32_t)) != cudaSuccess) break;
        if (cudaMalloc(&dFaceOffsets, (nf + 1) * sizeof(uint32_t)) != cudaSuccess) break;
        if (cudaMalloc(&dVertexFlags, nv * sizeof(uint32_t)) != cudaSuccess) break;
        if (cudaMalloc(&dVertexOffsets, (nv + 1) * sizeof(uint32_t)) != cudaSuccess) break;
        if (cudaMalloc(&dFacesIn, nf * 3 * sizeof(uint32_t)) != cudaSuccess) break;
        if (cudaMalloc(&dFacesOut, nf * 3 * sizeof(uint32_t)) != cudaSuccess) break;
        if (cudaMalloc(&dVerticesIn, nv * 3 * sizeof(float)) != cudaSuccess) break;
        if (cudaMalloc(&dVerticesOut, nv * 3 * sizeof(float)) != cudaSuccess) break;

        if (cudaMemcpy(dFacesIn, mesh.faces.Begin(), nf * 3 * sizeof(uint32_t),
                       cudaMemcpyHostToDevice) != cudaSuccess) break;
        if (cudaMemcpy(dVerticesIn, mesh.vertices.Begin(), nv * 3 * sizeof(float),
                       cudaMemcpyHostToDevice) != cudaSuccess) break;
        if (cudaMemset(dVertexFlags, 0, nv * sizeof(uint32_t)) != cudaSuccess) break;

        markFaces<<<blocks(nf), 256>>>(dFacesIn, dVerticesIn, nf, nv, dValidFaces);
        if (cudaGetLastError() != cudaSuccess) break;

        thrust::device_ptr<uint32_t> validPtr(dValidFaces);
        thrust::device_ptr<uint32_t> faceOff(dFaceOffsets);
        thrust::exclusive_scan(validPtr, validPtr + nf, faceOff);
        uint32_t* faceCountPtr = nullptr;
        if (cudaMallocHost(&faceCountPtr, sizeof(uint32_t)) != cudaSuccess) break;
        {
            uint32_t last = 0;
            if (cudaMemcpy(&last, dValidFaces + (nf - 1),
                           sizeof(uint32_t), cudaMemcpyDeviceToHost) != cudaSuccess) {
                cudaFreeHost(faceCountPtr);
                break;
            }
            if (cudaMemcpy(faceCountPtr, dFaceOffsets + (nf - 1),
                           sizeof(uint32_t), cudaMemcpyDeviceToHost) != cudaSuccess) {
                cudaFreeHost(faceCountPtr);
                break;
            }
            *faceCountPtr += last ? 1u : 0u;
        }
        const uint32_t compactedFaces = *faceCountPtr;
        cudaFreeHost(faceCountPtr);
        if (compactedFaces == 0 || compactedFaces == nf) {
            // No face removal; fall back so CPU Clean handles duplicate and
            // non-manifold topology as well.
            break;
        }

        compactFaces<<<blocks(nf), 256>>>(dFacesIn, dFaceOffsets, dValidFaces,
                                          nf, dFacesOut);
        if (cudaGetLastError() != cudaSuccess) break;
        markVertices<<<blocks(compactedFaces), 256>>>(dFacesOut, compactedFaces,
                                                     nv, dVertexFlags);
        if (cudaGetLastError() != cudaSuccess) break;

        thrust::device_ptr<uint32_t> vertexFlags(dVertexFlags);
        thrust::device_ptr<uint32_t> vertexOff(dVertexOffsets);
        thrust::exclusive_scan(vertexFlags, vertexFlags + nv, vertexOff);
        uint32_t* newVertexCountPtr = nullptr;
        if (cudaMallocHost(&newVertexCountPtr, sizeof(uint32_t)) != cudaSuccess) break;
        {
            uint32_t last = 0;
            if (cudaMemcpy(&last, dVertexFlags + (nv - 1), sizeof(uint32_t),
                           cudaMemcpyDeviceToHost) != cudaSuccess) {
                cudaFreeHost(newVertexCountPtr);
                break;
            }
            if (cudaMemcpy(newVertexCountPtr, dVertexOffsets + (nv - 1),
                           sizeof(uint32_t), cudaMemcpyDeviceToHost) != cudaSuccess) {
                cudaFreeHost(newVertexCountPtr);
                break;
            }
            *newVertexCountPtr += last ? 1u : 0u;
        }
        const uint32_t compactedVertices = *newVertexCountPtr;
        cudaFreeHost(newVertexCountPtr);
        if (compactedVertices == 0) break;

        compactVertices<<<blocks(nv), 256>>>(dVerticesIn, dVertexOffsets,
                                             dVertexFlags, nv, dVerticesOut);
        if (cudaGetLastError() != cudaSuccess) break;

        const bool hasNormals = mesh.vertexNormals.GetSize() == nv;
        if (hasNormals) {
            if (cudaMalloc(&dNormalsIn, nv * 3 * sizeof(float)) != cudaSuccess) break;
            if (cudaMalloc(&dNormalsOut, nv * 3 * sizeof(float)) != cudaSuccess) break;
            if (cudaMemcpy(dNormalsIn, mesh.vertexNormals.Begin(),
                           nv * 3 * sizeof(float),
                           cudaMemcpyHostToDevice) != cudaSuccess) break;
            compactNormals<<<blocks(nv), 256>>>(dNormalsIn, dVertexOffsets,
                                                dVertexFlags, nv, dNormalsOut);
            if (cudaGetLastError() != cudaSuccess) break;
        }

        remapFaces<<<blocks(compactedFaces), 256>>>(dFacesOut, dVertexOffsets,
                                                   dVertexFlags, compactedFaces);
        if (cudaGetLastError() != cudaSuccess) break;

        mesh.faces.Resize(compactedFaces);
        mesh.vertices.Resize(compactedVertices);
        if (cudaMemcpy(mesh.faces.Begin(), dFacesOut,
                       compactedFaces * 3 * sizeof(uint32_t),
                       cudaMemcpyDeviceToHost) != cudaSuccess) break;
        if (cudaMemcpy(mesh.vertices.Begin(), dVerticesOut,
                       compactedVertices * 3 * sizeof(float),
                       cudaMemcpyDeviceToHost) != cudaSuccess) break;
        if (hasNormals) {
            mesh.vertexNormals.Resize(compactedVertices);
            if (cudaMemcpy(mesh.vertexNormals.Begin(), dNormalsOut,
                           compactedVertices * 3 * sizeof(float),
                           cudaMemcpyDeviceToHost) != cudaSuccess) break;
        }
        mesh.faceNormals.Empty();
        mesh.faceTexcoords.Empty();
        mesh.faceFaces.Empty();
        mesh.vertexFaces.Empty();
        mesh.vertexVertices.Empty();
        std::fprintf(stderr,
                     "[GPU finalize] faces %u -> %u, vertices %u -> %u\n",
                     nf, compactedFaces, nv, compactedVertices);
        ok = true;
    } while (false);

    cudaFree(dValidFaces);
    cudaFree(dFaceOffsets);
    cudaFree(dVertexFlags);
    cudaFree(dVertexOffsets);
    cudaFree(dFacesIn);
    cudaFree(dFacesOut);
    cudaFree(dVerticesIn);
    cudaFree(dVerticesOut);
    cudaFree(dNormalsIn);
    cudaFree(dNormalsOut);
    return ok;
}

#endif // _USE_CUDA
