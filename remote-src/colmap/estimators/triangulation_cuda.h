#pragma once

#include <cstddef>
#include <cstdint>
#include <vector>

namespace colmap {

// Flat POD inputs deliberately avoid Eigen and Camera objects at the CUDA ABI.
struct CudaTriangulationObservation {
  double cam_from_world[12];
  double projection_center[3];
  double point_normalized[2];
  double point_pixel[2];
  // fx, fy, cx, cy, k1, k2, p1, p2 (COLMAP OPENCV model).
  double camera_params[8];
};

struct CudaTriangulationOptions {
  double min_tri_angle_radians = 0.0;
  double max_angular_error_radians = 0.0;
  double max_reprojection_error_pixels = 0.0;
  bool validate_angular_error = true;
  bool validate_reprojection_error = true;
};

struct CudaTriangulationResult {
  double xyz[3];
  std::uint8_t valid;
  std::uint8_t positive_depth;
  std::uint8_t sufficient_angle;
  std::uint8_t reserved;
  std::uint32_t num_inliers;
};

struct CudaContinuationCandidate {
  CudaTriangulationObservation observation;
  double xyz[3];
};

// Each track occupies observations[offsets[i]..offsets[i + 1]).
// CUDA/runtime failures are fatal and are never converted to CPU execution.
void TriangulateAndValidateCuda(
    const std::vector<CudaTriangulationObservation>& observations,
    const std::vector<std::uint32_t>& offsets,
    const CudaTriangulationOptions& options,
    std::vector<CudaTriangulationResult>* results,
    std::vector<std::uint8_t>* inlier_mask);

// Validates existing 3D points against new observations in one GPU launch.
void ValidateContinuationCuda(
    const std::vector<CudaContinuationCandidate>& candidates,
    double max_angular_error_radians,
    std::vector<std::uint8_t>* accepted);

}  // namespace colmap
