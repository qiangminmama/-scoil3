#include "colmap/estimators/triangulation_cuda.h"

#include <cuda_runtime.h>

#include <cfloat>
#include <cmath>
#include <sstream>
#include <stdexcept>

namespace colmap {
namespace {

#define CUDA_TRI_CHECK(call)                                                \
  do {                                                                      \
    const cudaError_t error = (call);                                       \
    if (error != cudaSuccess) {                                             \
      std::ostringstream message;                                           \
      message << #call << " failed: " << cudaGetErrorString(error);         \
      throw std::runtime_error(message.str());                              \
    }                                                                       \
  } while (false)

__device__ bool SolveSymmetric3x3(double a00,
                                  double a01,
                                  double a02,
                                  double a11,
                                  double a12,
                                  double a22,
                                  double b0,
                                  double b1,
                                  double b2,
                                  double* x) {
  const double c00 = a11 * a22 - a12 * a12;
  const double c01 = a02 * a12 - a01 * a22;
  const double c02 = a01 * a12 - a02 * a11;
  const double c11 = a00 * a22 - a02 * a02;
  const double c12 = a01 * a02 - a00 * a12;
  const double c22 = a00 * a11 - a01 * a01;
  const double det = a00 * c00 + a01 * c01 + a02 * c02;
  if (!isfinite(det) || fabs(det) < 1e-15) return false;
  const double inv_det = 1.0 / det;
  x[0] = (c00 * b0 + c01 * b1 + c02 * b2) * inv_det;
  x[1] = (c01 * b0 + c11 * b1 + c12 * b2) * inv_det;
  x[2] = (c02 * b0 + c12 * b1 + c22 * b2) * inv_det;
  return isfinite(x[0]) && isfinite(x[1]) && isfinite(x[2]);
}

__device__ void AccumulateEquation(const double* row,
                                   double rhs,
                                   double* ata,
                                   double* atb) {
  ata[0] += row[0] * row[0];
  ata[1] += row[0] * row[1];
  ata[2] += row[0] * row[2];
  ata[3] += row[1] * row[1];
  ata[4] += row[1] * row[2];
  ata[5] += row[2] * row[2];
  atb[0] += row[0] * rhs;
  atb[1] += row[1] * rhs;
  atb[2] += row[2] * rhs;
}

__device__ double Clamp(const double value, const double lo, const double hi) {
  return fmin(hi, fmax(lo, value));
}

__device__ bool TriangulatePair(
    const CudaTriangulationObservation& obs1,
    const CudaTriangulationObservation& obs2,
    double* xyz) {
  double ata[6] = {};
  double atb[3] = {};
  const CudaTriangulationObservation* pair[2] = {&obs1, &obs2};
  for (int i = 0; i < 2; ++i) {
    const auto& obs = *pair[i];
    const double u = obs.point_normalized[0];
    const double v = obs.point_normalized[1];
    const double row0[3] = {
        u * obs.cam_from_world[8] - obs.cam_from_world[0],
        u * obs.cam_from_world[9] - obs.cam_from_world[1],
        u * obs.cam_from_world[10] - obs.cam_from_world[2]};
    const double row1[3] = {
        v * obs.cam_from_world[8] - obs.cam_from_world[4],
        v * obs.cam_from_world[9] - obs.cam_from_world[5],
        v * obs.cam_from_world[10] - obs.cam_from_world[6]};
    AccumulateEquation(row0,
                       obs.cam_from_world[3] - u * obs.cam_from_world[11],
                       ata,
                       atb);
    AccumulateEquation(row1,
                       obs.cam_from_world[7] - v * obs.cam_from_world[11],
                       ata,
                       atb);
  }
  return SolveSymmetric3x3(ata[0],
                           ata[1],
                           ata[2],
                           ata[3],
                           ata[4],
                           ata[5],
                           atb[0],
                           atb[1],
                           atb[2],
                           xyz);
}

__device__ bool ValidateObservation(
    const CudaTriangulationObservation& obs,
    const CudaTriangulationOptions& options,
    const double* xyz,
    double* residual) {
  const double x = obs.cam_from_world[0] * xyz[0] +
                   obs.cam_from_world[1] * xyz[1] +
                   obs.cam_from_world[2] * xyz[2] + obs.cam_from_world[3];
  const double y = obs.cam_from_world[4] * xyz[0] +
                   obs.cam_from_world[5] * xyz[1] +
                   obs.cam_from_world[6] * xyz[2] + obs.cam_from_world[7];
  const double z = obs.cam_from_world[8] * xyz[0] +
                   obs.cam_from_world[9] * xyz[1] +
                   obs.cam_from_world[10] * xyz[2] + obs.cam_from_world[11];
  if (z <= 0.0 || !isfinite(z)) {
    *residual = DBL_MAX;
    return false;
  }

  const double nx = x / z;
  const double ny = y / z;
  bool inlier = true;
  *residual = 0.0;
  if (options.validate_angular_error) {
    const double ox = obs.point_normalized[0];
    const double oy = obs.point_normalized[1];
    const double dot = nx * ox + ny * oy + 1.0;
    const double denom =
        sqrt((nx * nx + ny * ny + 1.0) * (ox * ox + oy * oy + 1.0));
    const double angle = acos(Clamp(dot / denom, -1.0, 1.0));
    *residual += angle * angle;
    inlier =
        inlier && angle <= options.max_angular_error_radians;
  }
  if (options.validate_reprojection_error) {
    const double r2 = nx * nx + ny * ny;
    const double radial =
        1.0 + obs.camera_params[4] * r2 +
        obs.camera_params[5] * r2 * r2;
    const double dx = 2.0 * obs.camera_params[6] * nx * ny +
                      obs.camera_params[7] * (r2 + 2.0 * nx * nx);
    const double dy = obs.camera_params[6] * (r2 + 2.0 * ny * ny) +
                      2.0 * obs.camera_params[7] * nx * ny;
    const double px =
        obs.camera_params[0] * (nx * radial + dx) + obs.camera_params[2];
    const double py =
        obs.camera_params[1] * (ny * radial + dy) + obs.camera_params[3];
    const double ex = px - obs.point_pixel[0];
    const double ey = py - obs.point_pixel[1];
    const double reprojection_sq = ex * ex + ey * ey;
    *residual += reprojection_sq;
    inlier = inlier &&
             reprojection_sq <= options.max_reprojection_error_pixels *
                                    options.max_reprojection_error_pixels;
  }
  return inlier;
}

__global__ void TriangulateKernel(
    const CudaTriangulationObservation* observations,
    const std::uint32_t* offsets,
    const std::uint32_t num_tracks,
    const CudaTriangulationOptions options,
    CudaTriangulationResult* results,
    std::uint8_t* inlier_mask) {
  const std::uint32_t track_idx = blockIdx.x * blockDim.x + threadIdx.x;
  if (track_idx >= num_tracks) return;

  const std::uint32_t begin = offsets[track_idx];
  const std::uint32_t end = offsets[track_idx + 1];
  CudaTriangulationResult result{};
  if (end - begin < 2) {
    results[track_idx] = result;
    return;
  }

  // Generate two-view hypotheses on the GPU and select the largest consensus
  // set. Tracks up to COLMAP's exhaustive threshold (15 observations) test
  // every pair. Very long tracks are capped to keep one pathological track
  // from monopolizing a CUDA thread.
  constexpr std::uint32_t kMaxHypotheses = 512;
  double best_xyz[3] = {};
  std::uint32_t best_num_inliers = 0;
  double best_residual = DBL_MAX;
  std::uint32_t num_hypotheses = 0;
  for (std::uint32_t i = begin; i + 1 < end; ++i) {
    for (std::uint32_t j = i + 1; j < end; ++j) {
      double candidate_xyz[3];
      if (TriangulatePair(observations[i], observations[j], candidate_xyz)) {
        std::uint32_t num_inliers = 0;
        double residual_sum = 0.0;
        for (std::uint32_t k = begin; k < end; ++k) {
          double residual = 0.0;
          if (ValidateObservation(
                  observations[k], options, candidate_xyz, &residual)) {
            ++num_inliers;
            residual_sum += residual;
          }
        }
        if (num_inliers > best_num_inliers ||
            (num_inliers == best_num_inliers &&
             residual_sum < best_residual)) {
          best_num_inliers = num_inliers;
          best_residual = residual_sum;
          best_xyz[0] = candidate_xyz[0];
          best_xyz[1] = candidate_xyz[1];
          best_xyz[2] = candidate_xyz[2];
        }
      }
      if (++num_hypotheses >= kMaxHypotheses) break;
    }
    if (num_hypotheses >= kMaxHypotheses) break;
  }
  if (best_num_inliers < 2) {
    results[track_idx] = result;
    return;
  }

  // Re-estimate from the winning consensus set.
  double ata[6] = {};
  double atb[3] = {};
  for (std::uint32_t i = begin; i < end; ++i) {
    const auto& obs = observations[i];
    double residual = 0.0;
    if (!ValidateObservation(obs, options, best_xyz, &residual)) continue;
    const double u = obs.point_normalized[0];
    const double v = obs.point_normalized[1];
    const double row0[3] = {u * obs.cam_from_world[8] -
                                obs.cam_from_world[0],
                            u * obs.cam_from_world[9] -
                                obs.cam_from_world[1],
                            u * obs.cam_from_world[10] -
                                obs.cam_from_world[2]};
    const double row1[3] = {v * obs.cam_from_world[8] -
                                obs.cam_from_world[4],
                            v * obs.cam_from_world[9] -
                                obs.cam_from_world[5],
                            v * obs.cam_from_world[10] -
                                obs.cam_from_world[6]};
    AccumulateEquation(row0,
                       obs.cam_from_world[3] - u * obs.cam_from_world[11],
                       ata,
                       atb);
    AccumulateEquation(row1,
                       obs.cam_from_world[7] - v * obs.cam_from_world[11],
                       ata,
                       atb);
  }

  if (!SolveSymmetric3x3(ata[0],
                         ata[1],
                         ata[2],
                         ata[3],
                         ata[4],
                         ata[5],
                         atb[0],
                         atb[1],
                         atb[2],
                         result.xyz)) {
    results[track_idx] = result;
    return;
  }

  result.positive_depth = 1;
  result.sufficient_angle = options.min_tri_angle_radians <= 0.0;
  double max_angle = 0.0;
  for (std::uint32_t i = begin; i < end; ++i) {
    const auto& a = observations[i];
    const double ax = result.xyz[0] - a.projection_center[0];
    const double ay = result.xyz[1] - a.projection_center[1];
    const double az = result.xyz[2] - a.projection_center[2];
    const double an = sqrt(ax * ax + ay * ay + az * az);
    for (std::uint32_t j = begin; j < i; ++j) {
      const auto& b = observations[j];
      const double bx = result.xyz[0] - b.projection_center[0];
      const double by = result.xyz[1] - b.projection_center[1];
      const double bz = result.xyz[2] - b.projection_center[2];
      const double bn = sqrt(bx * bx + by * by + bz * bz);
      const double angle =
          acos(Clamp((ax * bx + ay * by + az * bz) / (an * bn), -1.0, 1.0));
      max_angle = fmax(max_angle, angle);
    }
  }
  result.sufficient_angle = max_angle >= options.min_tri_angle_radians;

  for (std::uint32_t i = begin; i < end; ++i) {
    const auto& obs = observations[i];
    const double z = obs.cam_from_world[8] * result.xyz[0] +
                     obs.cam_from_world[9] * result.xyz[1] +
                     obs.cam_from_world[10] * result.xyz[2] +
                     obs.cam_from_world[11];
    if (z <= 0.0) result.positive_depth = 0;

    double residual = 0.0;
    const bool inlier =
        ValidateObservation(obs, options, result.xyz, &residual);
    inlier_mask[i] = inlier ? 1 : 0;
    result.num_inliers += inlier ? 1 : 0;
  }
  result.valid = result.positive_depth && result.sufficient_angle &&
                 result.num_inliers >= 2;
  results[track_idx] = result;
}

__global__ void ValidateContinuationKernel(
    const CudaContinuationCandidate* candidates,
    const std::uint32_t num_candidates,
    const double max_angular_error_radians,
    std::uint8_t* accepted) {
  const std::uint32_t idx = blockIdx.x * blockDim.x + threadIdx.x;
  if (idx >= num_candidates) return;

  CudaTriangulationOptions options{};
  options.max_angular_error_radians = max_angular_error_radians;
  options.validate_angular_error = true;
  options.validate_reprojection_error = false;
  double residual = 0.0;
  accepted[idx] =
      ValidateObservation(candidates[idx].observation,
                          options,
                          candidates[idx].xyz,
                          &residual)
          ? 1
          : 0;
}

template <typename T>
class DeviceBuffer {
 public:
  explicit DeviceBuffer(const std::size_t count) : count_(count) {
    if (count_ > 0) {
      CUDA_TRI_CHECK(cudaMalloc(&ptr_, count_ * sizeof(T)));
    }
  }
  ~DeviceBuffer() { cudaFree(ptr_); }
  T* get() { return ptr_; }
  DeviceBuffer(const DeviceBuffer&) = delete;
  DeviceBuffer& operator=(const DeviceBuffer&) = delete;

 private:
  T* ptr_ = nullptr;
  std::size_t count_;
};

}  // namespace

void TriangulateAndValidateCuda(
    const std::vector<CudaTriangulationObservation>& observations,
    const std::vector<std::uint32_t>& offsets,
    const CudaTriangulationOptions& options,
    std::vector<CudaTriangulationResult>* results,
    std::vector<std::uint8_t>* inlier_mask) {
  if (results == nullptr || inlier_mask == nullptr || offsets.size() < 2 ||
      offsets.front() != 0 || offsets.back() != observations.size()) {
    throw std::invalid_argument("Invalid CUDA triangulation batch");
  }

  const std::size_t num_tracks = offsets.size() - 1;
  results->resize(num_tracks);
  inlier_mask->resize(observations.size());
  DeviceBuffer<CudaTriangulationObservation> d_observations(
      observations.size());
  DeviceBuffer<std::uint32_t> d_offsets(offsets.size());
  DeviceBuffer<CudaTriangulationResult> d_results(num_tracks);
  DeviceBuffer<std::uint8_t> d_inliers(observations.size());
  CUDA_TRI_CHECK(cudaMemcpy(d_observations.get(),
                            observations.data(),
                            observations.size() * sizeof(observations[0]),
                            cudaMemcpyHostToDevice));
  CUDA_TRI_CHECK(cudaMemcpy(d_offsets.get(),
                            offsets.data(),
                            offsets.size() * sizeof(offsets[0]),
                            cudaMemcpyHostToDevice));

  constexpr int kThreads = 256;
  TriangulateKernel<<<(num_tracks + kThreads - 1) / kThreads, kThreads>>>(
      d_observations.get(),
      d_offsets.get(),
      static_cast<std::uint32_t>(num_tracks),
      options,
      d_results.get(),
      d_inliers.get());
  CUDA_TRI_CHECK(cudaGetLastError());
  CUDA_TRI_CHECK(cudaDeviceSynchronize());
  CUDA_TRI_CHECK(cudaMemcpy(results->data(),
                            d_results.get(),
                            num_tracks * sizeof((*results)[0]),
                            cudaMemcpyDeviceToHost));
  CUDA_TRI_CHECK(cudaMemcpy(inlier_mask->data(),
                            d_inliers.get(),
                            observations.size() * sizeof((*inlier_mask)[0]),
                            cudaMemcpyDeviceToHost));
}

void ValidateContinuationCuda(
    const std::vector<CudaContinuationCandidate>& candidates,
    const double max_angular_error_radians,
    std::vector<std::uint8_t>* accepted) {
  if (accepted == nullptr || max_angular_error_radians <= 0.0) {
    throw std::invalid_argument("Invalid CUDA continuation batch");
  }
  accepted->resize(candidates.size());
  if (candidates.empty()) return;

  DeviceBuffer<CudaContinuationCandidate> d_candidates(candidates.size());
  DeviceBuffer<std::uint8_t> d_accepted(candidates.size());
  CUDA_TRI_CHECK(cudaMemcpy(d_candidates.get(),
                            candidates.data(),
                            candidates.size() * sizeof(candidates[0]),
                            cudaMemcpyHostToDevice));
  constexpr int kThreads = 256;
  ValidateContinuationKernel<<<
      (candidates.size() + kThreads - 1) / kThreads, kThreads>>>(
      d_candidates.get(),
      static_cast<std::uint32_t>(candidates.size()),
      max_angular_error_radians,
      d_accepted.get());
  CUDA_TRI_CHECK(cudaGetLastError());
  CUDA_TRI_CHECK(cudaDeviceSynchronize());
  CUDA_TRI_CHECK(cudaMemcpy(accepted->data(),
                            d_accepted.get(),
                            accepted->size() * sizeof((*accepted)[0]),
                            cudaMemcpyDeviceToHost));
}

}  // namespace colmap
