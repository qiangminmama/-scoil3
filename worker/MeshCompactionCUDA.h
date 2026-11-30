#pragma once

namespace MVS {
class Mesh;
// GPU pass that removes degenerate faces and unreferenced vertices and
// compacts the mesh arrays. Returns false when the fast path cannot be used.
bool GpuCompactMesh(Mesh& mesh);
void SetCudaFinalize(bool enabled);
bool CudaFinalizeEnabled();
}
