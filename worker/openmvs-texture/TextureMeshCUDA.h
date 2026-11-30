#pragma once

#include <cstdint>
#include <cstddef>

namespace MVS {

bool TextureMeshCUDARasterize(
    int device,
    const float* verticesXYZ,
    uint32_t vertexCount,
    const uint32_t* facesXYZ,
    uint32_t faceCount,
    const uint32_t* selectedFaces,
    uint32_t selectedFaceCount,
    const double* projection3x4,
    uint32_t width,
    uint32_t height,
    uint32_t* faceMap,
    float* depthMap);

// GPU reduction of the visible face map. faceMap uses 0xffffffff for empty
// pixels; image is interleaved BGR8 and grad is the per-pixel image gradient.
bool TextureMeshCUDAAccumulate(
    int device,
    const uint32_t* faceMap,
    const float* grad,
    const uint8_t* imageBGR,
    uint32_t pixelCount,
    uint32_t faceCount,
    float* quality,
    uint32_t* area,
    float* colorBGR);

bool TextureMeshCUDAPoisson(
    int device,
    const float* sourceBGR,
    float* destinationBGR,
    const uint8_t* mask,
    uint32_t width,
    uint32_t height,
    float bias,
    uint32_t iterations,
    float tolerance);

bool TextureMeshCUDABatchPoisson(
    int device,
    const float* sourceBGR,
    const float* boundaryBGR,
    const uint8_t* masks,
    const uint32_t* pixelPatches,
    const uint64_t* patchOffsets,
    const uint32_t* patchWidths,
    const uint32_t* patchHeights,
    uint32_t patchCount,
    uint64_t pixelCount,
    float bias,
    uint32_t iterations,
    float tolerance,
    uint8_t* outputBGR);

bool TextureMeshCUDALBP(
    int device, const uint32_t* labelOffsets, const uint32_t* labels,
    const float* costs, uint32_t nodeCount, const uint32_t* edgeSources,
    const uint32_t* edgeTargets, const uint32_t* incomingOffsets,
    const uint32_t* incomingEdges, uint32_t directedEdgeCount,
    uint32_t* outputLabels);

bool TextureMeshCUDACG(int device, uint32_t rows, const int* offsets,
    const int* columns, const float* values, const float* rhs, float* solution);

bool TextureMeshCUDAPack(int device, uint32_t count, const int* widths,
    const int* heights, int size, int* positionsXY, bool* fits);

bool TextureMeshCUDAFindContainingPatches(
    int device, uint32_t count, const uint32_t* labels,
    const int* rectsXYWH, uint32_t* parents);

struct TextureMeshCUDAPatch {
    const uint8_t* pixels;
    size_t stride;
    uint32_t width, height, x, y;
};

bool TextureMeshCUDAAtlas(int device, const TextureMeshCUDAPatch* patches,
    uint32_t patchCount, const uint32_t* facePatches, uint32_t faceCount,
    float* texcoordsXY, uint32_t size, const uint8_t* emptyBGR,
    uint8_t* atlasBGR);

}
