#include "colmap/estimators/triangulation_cuda.h"

#include <chrono>
#include <cmath>
#include <cstdint>
#include <iostream>
#include <stdexcept>
#include <string>
#include <vector>

namespace colmap {

void Require(const bool condition, const std::string& message) {
  if (!condition) {
    throw std::runtime_error(message);
  }
}

CudaTriangulationObservation MakeObservation(const double camera_x,
                                             const double point_x,
                                             const double point_y,
                                             const double point_z,
                                             const double pixel_offset_x = 0.0) {
  CudaTriangulationObservation observation{};
  observation.cam_from_world[0] = 1.0;
  observation.cam_from_world[5] = 1.0;
  observation.cam_from_world[10] = 1.0;
  observation.cam_from_world[3] = -camera_x;
  observation.projection_center[0] = camera_x;
  const double normalized_x = (point_x - camera_x) / point_z;
  const double normalized_y = point_y / point_z;
  observation.point_normalized[0] = normalized_x;
  observation.point_normalized[1] = normalized_y;
  observation.camera_params[0] = 1000.0;
  observation.camera_params[1] = 1000.0;
  observation.camera_params[2] = 512.0;
  observation.camera_params[3] = 384.0;
  observation.point_pixel[0] =
      observation.camera_params[0] * normalized_x +
      observation.camera_params[2] + pixel_offset_x;
  observation.point_pixel[1] =
      observation.camera_params[1] * normalized_y +
      observation.camera_params[3];
  return observation;
}

CudaTriangulationOptions TestOptions() {
  CudaTriangulationOptions options;
  options.min_tri_angle_radians = 0.01;
  options.max_angular_error_radians = 1e-5;
  options.max_reprojection_error_pixels = 1.0;
  return options;
}

void TestValidTwoViewPoint() {
  const std::vector<CudaTriangulationObservation> observations = {
      MakeObservation(-1.0, 0.25, -0.1, 5.0),
      MakeObservation(1.0, 0.25, -0.1, 5.0)};
  const std::vector<std::uint32_t> offsets = {0, 2};
  std::vector<CudaTriangulationResult> results;
  std::vector<std::uint8_t> inliers;
  TriangulateAndValidateCuda(
      observations, offsets, TestOptions(), &results, &inliers);
  Require(results.size() == 1, "two-view result count");
  Require(results[0].valid == 1, "valid two-view point rejected");
  Require(results[0].num_inliers == 2, "two-view inlier count");
  Require(std::abs(results[0].xyz[0] - 0.25) < 1e-9, "two-view x");
  Require(std::abs(results[0].xyz[1] + 0.1) < 1e-9, "two-view y");
  Require(std::abs(results[0].xyz[2] - 5.0) < 1e-9, "two-view z");
}

void TestNegativeDepth() {
  const std::vector<CudaTriangulationObservation> observations = {
      MakeObservation(-1.0, 0.0, 0.0, -5.0),
      MakeObservation(1.0, 0.0, 0.0, -5.0)};
  const std::vector<std::uint32_t> offsets = {0, 2};
  std::vector<CudaTriangulationResult> results;
  std::vector<std::uint8_t> inliers;
  TriangulateAndValidateCuda(
      observations, offsets, TestOptions(), &results, &inliers);
  Require(results[0].valid == 0, "negative-depth point accepted");
  Require(results[0].positive_depth == 0, "negative depth flag");
}

void TestInsufficientAngle() {
  const std::vector<CudaTriangulationObservation> observations = {
      MakeObservation(-0.001, 0.0, 0.0, 100.0),
      MakeObservation(0.001, 0.0, 0.0, 100.0)};
  const std::vector<std::uint32_t> offsets = {0, 2};
  auto options = TestOptions();
  options.min_tri_angle_radians = 0.01;
  std::vector<CudaTriangulationResult> results;
  std::vector<std::uint8_t> inliers;
  TriangulateAndValidateCuda(
      observations, offsets, options, &results, &inliers);
  Require(results[0].valid == 0, "low-angle point accepted");
  Require(results[0].sufficient_angle == 0, "low-angle flag");
}

void TestReprojectionThreshold() {
  const std::vector<CudaTriangulationObservation> observations = {
      MakeObservation(-1.0, 0.0, 0.0, 5.0),
      MakeObservation(1.0, 0.0, 0.0, 5.0, 2.0)};
  const std::vector<std::uint32_t> offsets = {0, 2};
  auto options = TestOptions();
  options.validate_angular_error = false;
  std::vector<CudaTriangulationResult> results;
  std::vector<std::uint8_t> inliers;
  TriangulateAndValidateCuda(
      observations, offsets, options, &results, &inliers);
  Require(inliers.size() == 2, "reprojection mask size");
  Require(inliers[0] == 1, "valid reprojection rejected");
  Require(inliers[1] == 0, "invalid reprojection accepted");
}

void TestLargeBatch() {
  constexpr std::uint32_t kNumTracks = 65536;
  std::vector<CudaTriangulationObservation> observations;
  std::vector<std::uint32_t> offsets;
  observations.reserve(kNumTracks * 2);
  offsets.reserve(kNumTracks + 1);
  for (std::uint32_t i = 0; i < kNumTracks; ++i) {
    offsets.push_back(static_cast<std::uint32_t>(observations.size()));
    observations.push_back(MakeObservation(-1.0, 0.1, 0.2, 5.0));
    observations.push_back(MakeObservation(1.0, 0.1, 0.2, 5.0));
  }
  offsets.push_back(static_cast<std::uint32_t>(observations.size()));
  std::vector<CudaTriangulationResult> results;
  std::vector<std::uint8_t> inliers;
  TriangulateAndValidateCuda(
      observations, offsets, TestOptions(), &results, &inliers);
  Require(results.size() == kNumTracks, "large batch result count");
  Require(results.front().valid == 1, "large batch first result");
  Require(results.back().valid == 1, "large batch last result");
}

}  // namespace colmap

int main(int argc, char** argv) {
  colmap::TestValidTwoViewPoint();
  colmap::TestNegativeDepth();
  colmap::TestInsufficientAngle();
  colmap::TestReprojectionThreshold();
  const int repetitions = argc > 1 ? std::stoi(argv[1]) : 1;
  const auto start = std::chrono::steady_clock::now();
  for (int i = 0; i < repetitions; ++i) {
    colmap::TestLargeBatch();
  }
  const double seconds =
      std::chrono::duration<double>(std::chrono::steady_clock::now() - start)
          .count();
  const double tracks = 65536.0 * repetitions;
  std::cout << "All CUDA triangulation tests passed" << std::endl;
  std::cout << "large_batch_tracks=" << static_cast<std::uint64_t>(tracks)
            << " elapsed_seconds=" << seconds
            << " tracks_per_second=" << tracks / seconds << std::endl;
  return 0;
}
