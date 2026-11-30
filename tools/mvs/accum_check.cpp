// Correctness check for TextureMeshCUDAAccumulate against a CPU reference that
// mirrors the v2.1.0 SceneTexture.cpp per-pixel loop exactly:
//
//   if (idxFace == NO_ID) continue;
//   area++; quality += imageGradMag(j,i); color += Color(image(j,i));
//
// area is an integer count and must match bit-exactly. quality and colour are
// float sums, so the GPU's atomicAdd ordering can differ from the CPU's raster
// order; this reports the worst relative deviation so the claim "only the order
// of the float additions differs" is measured rather than asserted.
#include "TextureMeshCUDA.h"
#include <cmath>
#include <cstdint>
#include <cstdio>
#include <random>
#include <vector>

int main() {
    // Shaped like a real view: 2.64 MPixels over ~2M faces, with holes.
    const uint32_t width = 2048, height = 1288;
    const uint32_t pixels = width * height;
    const uint32_t faceCount = 600000;
    const uint32_t NO_ID = 0xffffffffu;

    std::mt19937 rng(12345);
    std::uniform_int_distribution<uint32_t> faceDist(0, faceCount - 1);
    std::uniform_real_distribution<float> gradDist(0.f, 40.f);
    std::uniform_int_distribution<int> byteDist(0, 255);

    std::vector<uint32_t> faceMap(pixels);
    std::vector<float> grad(pixels);
    std::vector<uint8_t> image((size_t)pixels * 3);
    for (uint32_t i = 0; i < pixels; ++i) {
        // ~30% background, and clustered faces so many pixels share a face,
        // which is what makes the atomic accumulation order matter.
        faceMap[i] = (rng() % 10 < 3) ? NO_ID : (faceDist(rng) / 7) * 7 % faceCount;
        grad[i] = gradDist(rng);
        for (int c = 0; c < 3; ++c) image[(size_t)i * 3 + c] = (uint8_t)byteDist(rng);
    }

    // ---- CPU reference (v2.1.0 semantics) ----
    std::vector<float> refQuality(faceCount, 0.f), refColor((size_t)faceCount * 3, 0.f);
    std::vector<uint32_t> refArea(faceCount, 0u);
    for (uint32_t i = 0; i < pixels; ++i) {
        const uint32_t f = faceMap[i];
        if (f == NO_ID || f >= faceCount) continue;
        refArea[f] += 1u;
        refQuality[f] += grad[i];
        for (int c = 0; c < 3; ++c)
            refColor[(size_t)f * 3 + c] += (float)image[(size_t)i * 3 + c];
    }

    // ---- GPU ----
    std::vector<float> gpuQuality(faceCount, 0.f), gpuColor((size_t)faceCount * 3, 0.f);
    std::vector<uint32_t> gpuArea(faceCount, 0u);
    if (!MVS::TextureMeshCUDAAccumulate(0, faceMap.data(), grad.data(), image.data(),
                                        pixels, faceCount,
                                        gpuQuality.data(), gpuArea.data(), gpuColor.data())) {
        std::puts("FAIL: TextureMeshCUDAAccumulate returned false");
        return 1;
    }

    // ---- compare ----
    uint64_t areaMismatch = 0, covered = 0;
    double worstQuality = 0, worstColor = 0;
    for (uint32_t f = 0; f < faceCount; ++f) {
        if (refArea[f] != gpuArea[f]) ++areaMismatch;
        if (!refArea[f]) continue;
        ++covered;
        const double q = std::fabs((double)gpuQuality[f] - refQuality[f]);
        if (refQuality[f] > 0) worstQuality = std::max(worstQuality, q / refQuality[f]);
        for (int c = 0; c < 3; ++c) {
            const size_t k = (size_t)f * 3 + c;
            const double d = std::fabs((double)gpuColor[k] - refColor[k]);
            if (refColor[k] > 0) worstColor = std::max(worstColor, d / refColor[k]);
        }
    }
    std::printf("faces covered        : %llu / %u\n", (unsigned long long)covered, faceCount);
    std::printf("area mismatches      : %llu  (must be 0)\n", (unsigned long long)areaMismatch);
    std::printf("worst rel dev quality: %.3e\n", worstQuality);
    std::printf("worst rel dev colour : %.3e\n", worstColor);

    if (areaMismatch) { std::puts("FAIL: pixel counts differ"); return 2; }
    // float32 sums of up to ~1e4 terms; 1e-5 relative is the float epsilon band.
    if (worstQuality > 1e-5 || worstColor > 1e-5) { std::puts("FAIL: sums deviate beyond float rounding"); return 3; }
    std::puts("PASS: GPU face-map reduction matches the CPU loop within float rounding");
    return 0;
}
