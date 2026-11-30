// Copyright (c) 2023, ETH Zurich and UNC Chapel Hill.
// All rights reserved.
//
// Redistribution and use in source and binary forms, with or without
// modification, are permitted provided that the following conditions are met:
//
//     * Redistributions of source code must retain the above copyright
//       notice, this list of conditions and the following disclaimer.
//
//     * Redistributions in binary form must reproduce the above copyright
//       notice, this list of conditions and the following disclaimer in the
//       documentation and/or other materials provided with the distribution.
//
//     * Neither the name of ETH Zurich and UNC Chapel Hill nor the names of
//       its contributors may be used to endorse or promote products derived
//       from this software without specific prior written permission.
//
// THIS SOFTWARE IS PROVIDED BY THE COPYRIGHT HOLDERS AND CONTRIBUTORS "AS IS"
// AND ANY EXPRESS OR IMPLIED WARRANTIES, INCLUDING, BUT NOT LIMITED TO, THE
// IMPLIED WARRANTIES OF MERCHANTABILITY AND FITNESS FOR A PARTICULAR PURPOSE
// ARE DISCLAIMED. IN NO EVENT SHALL THE COPYRIGHT HOLDERS OR CONTRIBUTORS BE
// LIABLE FOR ANY DIRECT, INDIRECT, INCIDENTAL, SPECIAL, EXEMPLARY, OR
// CONSEQUENTIAL DAMAGES (INCLUDING, BUT NOT LIMITED TO, PROCUREMENT OF
// SUBSTITUTE GOODS OR SERVICES; LOSS OF USE, DATA, OR PROFITS; OR BUSINESS
// INTERRUPTION) HOWEVER CAUSED AND ON ANY THEORY OF LIABILITY, WHETHER IN
// CONTRACT, STRICT LIABILITY, OR TORT (INCLUDING NEGLIGENCE OR OTHERWISE)
// ARISING IN ANY WAY OUT OF THE USE OF THIS SOFTWARE, EVEN IF ADVISED OF THE
// POSSIBILITY OF SUCH DAMAGE.

#include "colmap/sfm/incremental_triangulator.h"

#include "colmap/estimators/triangulation.h"
#ifdef COLMAP_CUDA_ENABLED
#include "colmap/estimators/triangulation_cuda.h"
#endif
#include "colmap/scene/projection.h"
#include "colmap/util/misc.h"

#include <chrono>

namespace colmap {
namespace {

bool TriangulateTrack(
    const EstimateTriangulationOptions& options,
    const std::vector<IncrementalTriangulator::CorrData>& corrs_data,
    std::vector<char>& inlier_mask,
    Eigen::Vector3d& xyz) {
  std::vector<Eigen::Vector2d> points;
  points.resize(corrs_data.size());
  std::vector<Rigid3d const*> cams_from_world;
  cams_from_world.resize(corrs_data.size());
  std::vector<Camera const*> cameras;
  cameras.resize(corrs_data.size());
  for (size_t i = 0; i < corrs_data.size(); ++i) {
    const auto& corr_data = corrs_data[i];
    points[i] = corr_data.point2D->xy;
    cams_from_world[i] = &corr_data.image->CamFromWorld();
    cameras[i] = corr_data.camera;
  }

  // Enforce exhaustive sampling for small track lengths.
  EstimateTriangulationOptions options_(options);
  const size_t kExhaustiveSamplingThreshold = 15;
  if (points.size() <= kExhaustiveSamplingThreshold) {
    options_.ransac_options.min_num_trials = NChooseK(points.size(), 2);
  }

  return EstimateTriangulation(
      options_, points, cams_from_world, cameras, &inlier_mask, &xyz);
}

}  // namespace

bool IncrementalTriangulator::Options::Check() const {
  CHECK_OPTION_GE(max_transitivity, 0);
  CHECK_OPTION_GT(create_max_angle_error, 0);
  CHECK_OPTION_GT(continue_max_angle_error, 0);
  CHECK_OPTION_GT(merge_max_reproj_error, 0);
  CHECK_OPTION_GT(complete_max_reproj_error, 0);
  CHECK_OPTION_GE(complete_max_transitivity, 0);
  CHECK_OPTION_GT(re_max_angle_error, 0);
  CHECK_OPTION_GE(re_min_ratio, 0);
  CHECK_OPTION_LE(re_min_ratio, 1);
  CHECK_OPTION_GE(re_max_trials, 0);
  CHECK_OPTION_GT(min_angle, 0);
  return true;
}

IncrementalTriangulator::IncrementalTriangulator(
    std::shared_ptr<const CorrespondenceGraph> correspondence_graph,
    Reconstruction& reconstruction,
    std::shared_ptr<ObservationManager> obs_manager)
    : correspondence_graph_(std::move(correspondence_graph)),
      reconstruction_(reconstruction),
      obs_manager_(std::move(obs_manager)) {
  if (!obs_manager_) {
    obs_manager_ = std::make_shared<ObservationManager>(reconstruction_,
                                                        correspondence_graph_);
  }
}

size_t IncrementalTriangulator::TriangulateImage(const Options& options,
                                                 const image_t image_id) {
  THROW_CHECK(options.Check());

  size_t num_tris = 0;

  ClearCaches();

  const Image& image = reconstruction_.Image(image_id);
  if (!image.HasPose()) {
    return num_tris;
  }

  if (HasCameraBogusParams(options, *image.CameraPtr())) {
    return num_tris;
  }

  // Correspondence data for reference observation in given image. We iterate
  // over all observations of the image and each observation once becomes
  // the reference correspondence.
  CorrData ref_corr_data;
  ref_corr_data.image_id = image_id;
  ref_corr_data.image = &image;
  ref_corr_data.camera = image.CameraPtr();

  // Container for correspondences from reference observation to other images.
  std::vector<CorrData> corrs_data;
#ifdef COLMAP_CUDA_ENABLED
  std::vector<std::vector<CorrData>> cuda_tracks;
  constexpr size_t kCudaBatchSize = 2048;
  auto flush_cuda_tracks = [&]() {
    num_tris += CreateCudaBatch(options, cuda_tracks);
    cuda_tracks.clear();
  };
#endif

  // Try to triangulate all image observations.
  for (point2D_t point2D_idx = 0; point2D_idx < image.NumPoints2D();
       ++point2D_idx) {
    const size_t num_triangulated =
        Find(options,
             image_id,
             point2D_idx,
             static_cast<size_t>(options.max_transitivity),
             &corrs_data);
    if (corrs_data.empty()) {
      continue;
    }

    const Point2D& point2D = image.Point2D(point2D_idx);
    ref_corr_data.point2D_idx = point2D_idx;
    ref_corr_data.point2D = &point2D;

    if (num_triangulated == 0) {
      corrs_data.push_back(ref_corr_data);
#ifdef COLMAP_CUDA_ENABLED
      cuda_tracks.push_back(corrs_data);
#else
      num_tris += Create(options, corrs_data);
#endif
    } else {
      // Continue correspondences to existing 3D points.
      num_tris += Continue(options, ref_corr_data, corrs_data);
      // Create points from correspondences that are not continued.
      corrs_data.push_back(ref_corr_data);
#ifdef COLMAP_CUDA_ENABLED
      cuda_tracks.push_back(corrs_data);
#else
      num_tris += Create(options, corrs_data);
#endif
    }
#ifdef COLMAP_CUDA_ENABLED
    if (cuda_tracks.size() >= kCudaBatchSize) flush_cuda_tracks();
#endif
  }

#ifdef COLMAP_CUDA_ENABLED
  if (!cuda_tracks.empty()) flush_cuda_tracks();
#endif
  return num_tris;
}

size_t IncrementalTriangulator::CompleteImage(const Options& options,
                                              const image_t image_id) {
  THROW_CHECK(options.Check());

  size_t num_tris = 0;

  ClearCaches();

  const Image& image = reconstruction_.Image(image_id);
  if (!image.HasPose()) {
    return num_tris;
  }

  const Camera& camera = *image.CameraPtr();
  if (HasCameraBogusParams(options, camera)) {
    return num_tris;
  }

  // Setup estimation options.
  EstimateTriangulationOptions tri_options;
  tri_options.min_tri_angle = DegToRad(options.min_angle);
  tri_options.residual_type =
      TriangulationEstimator::ResidualType::REPROJECTION_ERROR;
  tri_options.ransac_options.max_error = options.complete_max_reproj_error;

  // Correspondence data for reference observation in given image. We iterate
  // over all observations of the image and each observation once becomes
  // the reference correspondence.
  CorrData ref_corr_data;
  ref_corr_data.image_id = image_id;
  ref_corr_data.image = &image;
  ref_corr_data.camera = &camera;

  // Container for correspondences from reference observation to other images.
  std::vector<CorrData> corrs_data;

  for (point2D_t point2D_idx = 0; point2D_idx < image.NumPoints2D();
       ++point2D_idx) {
    const Point2D& point2D = image.Point2D(point2D_idx);
    if (point2D.HasPoint3D()) {
      // Complete existing track.
      num_tris += Complete(options, point2D.point3D_id);
      continue;
    }

    if (options.ignore_two_view_tracks &&
        correspondence_graph_->IsTwoViewObservation(image_id, point2D_idx)) {
      continue;
    }

    const size_t num_triangulated =
        Find(options,
             image_id,
             point2D_idx,
             static_cast<size_t>(options.max_transitivity),
             &corrs_data);
    if (num_triangulated || corrs_data.empty()) {
      continue;
    }

    ref_corr_data.point2D = &point2D;
    ref_corr_data.point2D_idx = point2D_idx;
    corrs_data.push_back(ref_corr_data);

    // Estimate triangulation.
    Eigen::Vector3d xyz;
    std::vector<char> inlier_mask;
    if (!TriangulateTrack(tri_options, corrs_data, inlier_mask, xyz)) {
      continue;
    }

    // Add inliers to estimated track.
    Track track;
    track.Reserve(corrs_data.size());
    for (size_t i = 0; i < inlier_mask.size(); ++i) {
      if (inlier_mask[i]) {
        const CorrData& corr_data = corrs_data[i];
        track.AddElement(corr_data.image_id, corr_data.point2D_idx);
        num_tris += 1;
      }
    }

    const point3D_t point3D_id = obs_manager_->AddPoint3D(xyz, track);
    modified_point3D_ids_.insert(point3D_id);
  }

  return num_tris;
}

size_t IncrementalTriangulator::CompleteTracks(
    const Options& options, const std::unordered_set<point3D_t>& point3D_ids) {
  THROW_CHECK(options.Check());

  size_t num_completed = 0;

  ClearCaches();

  for (const point3D_t point3D_id : point3D_ids) {
    num_completed += Complete(options, point3D_id);
  }

  return num_completed;
}

size_t IncrementalTriangulator::CompleteAllTracks(const Options& options) {
  THROW_CHECK(options.Check());

  size_t num_completed = 0;

  ClearCaches();

  for (const point3D_t point3D_id : reconstruction_.Point3DIds()) {
    num_completed += Complete(options, point3D_id);
  }

  return num_completed;
}

size_t IncrementalTriangulator::MergeTracks(
    const Options& options, const std::unordered_set<point3D_t>& point3D_ids) {
  THROW_CHECK(options.Check());

  size_t num_merged = 0;

  ClearCaches();

  for (const point3D_t point3D_id : point3D_ids) {
    num_merged += Merge(options, point3D_id);
  }

  return num_merged;
}

size_t IncrementalTriangulator::MergeAllTracks(const Options& options) {
  THROW_CHECK(options.Check());

  size_t num_merged = 0;

  ClearCaches();

  for (const point3D_t point3D_id : reconstruction_.Point3DIds()) {
    num_merged += Merge(options, point3D_id);
  }

  return num_merged;
}

size_t IncrementalTriangulator::Retriangulate(const Options& options) {
  THROW_CHECK(options.Check());

  const auto start_time = std::chrono::steady_clock::now();
  size_t num_tris = 0;
  size_t num_pairs_considered = 0;
  size_t num_pairs_selected = 0;
  size_t num_correspondences_scanned = 0;
  size_t num_continuation_candidates = 0;
  size_t num_create_candidates = 0;

  ClearCaches();

  Options re_options = options;
  re_options.continue_max_angle_error = options.re_max_angle_error;

#ifdef COLMAP_CUDA_ENABLED
  std::vector<std::vector<CorrData>> cuda_tracks;
  constexpr size_t kCudaRetriangulationBatchSize = 2048;
  std::vector<CudaContinuation> cuda_continuations;
  cuda_continuations.reserve(kCudaRetriangulationBatchSize);
  auto flush_cuda_tracks = [&]() {
    if (cuda_tracks.empty()) return;
    num_tris += CreateCudaBatch(options, cuda_tracks);
    cuda_tracks.clear();
  };
  auto flush_cuda_continuations = [&]() {
    if (cuda_continuations.empty()) return;
    num_tris += ContinueCudaBatch(re_options, cuda_continuations);
    cuda_continuations.clear();
  };
#endif

  for (const auto& image_pair : obs_manager_->ImagePairs()) {
    ++num_pairs_considered;
    // Only perform retriangulation for under-reconstructed image pairs.
    const double tri_ratio =
        static_cast<double>(image_pair.second.num_tri_corrs) /
        static_cast<double>(image_pair.second.num_total_corrs);
    if (tri_ratio >= options.re_min_ratio) {
      continue;
    }

    // Check if images are registered yet.

    image_t image_id1;
    image_t image_id2;
    std::tie(image_id1, image_id2) =
        Database::PairIdToImagePair(image_pair.first);

    const Image& image1 = reconstruction_.Image(image_id1);
    if (!image1.HasPose()) {
      continue;
    }

    const Image& image2 = reconstruction_.Image(image_id2);
    if (!image2.HasPose()) {
      continue;
    }

    // Only perform retriangulation for a maximum number of trials.

    int& num_re_trials = re_num_trials_[image_pair.first];
    if (num_re_trials >= options.re_max_trials) {
      continue;
    }
    num_re_trials += 1;

    const Camera& camera1 = *image1.CameraPtr();
    const Camera& camera2 = *image2.CameraPtr();
    if (HasCameraBogusParams(options, camera1) ||
        HasCameraBogusParams(options, camera2)) {
      continue;
    }

    ++num_pairs_selected;

    // Find correspondences and perform retriangulation.

    const FeatureMatches& corrs =
        correspondence_graph_->FindCorrespondencesBetweenImages(image_id1,
                                                                image_id2);

    for (const auto& corr : corrs) {
      ++num_correspondences_scanned;
      const Point2D& point2D1 = image1.Point2D(corr.point2D_idx1);
      const Point2D& point2D2 = image2.Point2D(corr.point2D_idx2);

      // Two cases are possible here: both points belong to the same 3D point
      // or to different 3D points. In the former case, there is nothing
      // to do. In the latter case, we do not attempt retriangulation,
      // as retriangulated correspondences are very likely bogus and
      // would therefore destroy both 3D points if merged.
      if (point2D1.HasPoint3D() && point2D2.HasPoint3D()) {
        continue;
      }

      CorrData corr_data1;
      corr_data1.image_id = image_id1;
      corr_data1.point2D_idx = corr.point2D_idx1;
      corr_data1.image = &image1;
      corr_data1.camera = &camera1;
      corr_data1.point2D = &point2D1;

      CorrData corr_data2;
      corr_data2.image_id = image_id2;
      corr_data2.point2D_idx = corr.point2D_idx2;
      corr_data2.image = &image2;
      corr_data2.camera = &camera2;
      corr_data2.point2D = &point2D2;

      if (point2D1.HasPoint3D() && !point2D2.HasPoint3D()) {
#ifdef COLMAP_CUDA_ENABLED
        cuda_continuations.push_back(
            {corr_data2, point2D1.point3D_id});
        ++num_continuation_candidates;
        if (cuda_continuations.size() >= kCudaRetriangulationBatchSize) {
          flush_cuda_continuations();
        }
#else
        const std::vector<CorrData> corrs_data1 = {corr_data1};
        num_tris += Continue(re_options, corr_data2, corrs_data1);
#endif
      } else if (!point2D1.HasPoint3D() && point2D2.HasPoint3D()) {
#ifdef COLMAP_CUDA_ENABLED
        cuda_continuations.push_back(
            {corr_data1, point2D2.point3D_id});
        ++num_continuation_candidates;
        if (cuda_continuations.size() >= kCudaRetriangulationBatchSize) {
          flush_cuda_continuations();
        }
#else
        const std::vector<CorrData> corrs_data2 = {corr_data2};
        num_tris += Continue(re_options, corr_data1, corrs_data2);
#endif
      } else if (!point2D1.HasPoint3D() && !point2D2.HasPoint3D()) {
        const std::vector<CorrData> corrs_data = {corr_data1, corr_data2};
        // Do not use larger triangulation threshold as this causes
        // significant drift when creating points (options vs. re_options).
#ifdef COLMAP_CUDA_ENABLED
        cuda_tracks.push_back(corrs_data);
        ++num_create_candidates;
        if (cuda_tracks.size() >= kCudaRetriangulationBatchSize) {
          flush_cuda_tracks();
        }
#else
        num_tris += Create(options, corrs_data);
#endif
      }
      // Else both points have a 3D point, but we do not want to
      // merge points in retriangulation.
    }
  }

#ifdef COLMAP_CUDA_ENABLED
  flush_cuda_tracks();
  flush_cuda_continuations();
#endif
  const double elapsed_seconds =
      std::chrono::duration<double>(std::chrono::steady_clock::now() -
                                    start_time)
          .count();
  LOG(INFO) << "Retriangulate summary: " << num_pairs_considered
            << " image pairs considered, " << num_pairs_selected
            << " selected, " << num_correspondences_scanned
            << " correspondences scanned, " << num_create_candidates
            << " CUDA creation candidates, " << num_continuation_candidates
            << " continuation candidates, " << num_tris
            << " accepted observations in " << elapsed_seconds << " s";
  return num_tris;
}

void IncrementalTriangulator::AddModifiedPoint3D(const point3D_t point3D_id) {
  modified_point3D_ids_.insert(point3D_id);
}

const std::unordered_set<point3D_t>&
IncrementalTriangulator::GetModifiedPoints3D() {
  // First remove any missing 3D points from the set.
  for (auto it = modified_point3D_ids_.begin();
       it != modified_point3D_ids_.end();) {
    if (reconstruction_.ExistsPoint3D(*it)) {
      ++it;
    } else {
      modified_point3D_ids_.erase(it++);
    }
  }
  return modified_point3D_ids_;
}

void IncrementalTriangulator::ClearModifiedPoints3D() {
  modified_point3D_ids_.clear();
}

void IncrementalTriangulator::ClearCaches() {
  camera_has_bogus_params_.clear();
  merge_trials_.clear();
  found_corrs_.clear();
}

size_t IncrementalTriangulator::Find(const Options& options,
                                     const image_t image_id,
                                     const point2D_t point2D_idx,
                                     const size_t transitivity,
                                     std::vector<CorrData>* corrs_data) {
  correspondence_graph_->ExtractTransitiveCorrespondences(
      image_id, point2D_idx, transitivity, &found_corrs_);

  corrs_data->clear();
  corrs_data->reserve(found_corrs_.size());

  size_t num_triangulated = 0;

  for (const auto& corr : found_corrs_) {
    const Image& corr_image = reconstruction_.Image(corr.image_id);
    if (!corr_image.HasPose()) {
      continue;
    }

    const Camera& corr_camera = *corr_image.CameraPtr();
    if (HasCameraBogusParams(options, corr_camera)) {
      continue;
    }

    CorrData corr_data;
    corr_data.image_id = corr.image_id;
    corr_data.point2D_idx = corr.point2D_idx;
    corr_data.image = &corr_image;
    corr_data.camera = &corr_camera;
    corr_data.point2D = &corr_image.Point2D(corr.point2D_idx);

    corrs_data->push_back(corr_data);

    if (corr_data.point2D->HasPoint3D()) {
      num_triangulated += 1;
    }
  }

  return num_triangulated;
}

size_t IncrementalTriangulator::Create(
    const Options& options, const std::vector<CorrData>& corrs_data) {
  // Extract correspondences without an existing triangulated observation.
  std::vector<CorrData> create_corrs_data;
  create_corrs_data.reserve(corrs_data.size());
  for (const CorrData& corr_data : corrs_data) {
    if (!corr_data.point2D->HasPoint3D()) {
      create_corrs_data.push_back(corr_data);
    }
  }

  if (create_corrs_data.size() < 2) {
    // Need at least two observations for triangulation.
    return 0;
  } else if (options.ignore_two_view_tracks && create_corrs_data.size() == 2) {
    const CorrData& corr_data1 = create_corrs_data[0];
    if (correspondence_graph_->IsTwoViewObservation(corr_data1.image_id,
                                                    corr_data1.point2D_idx)) {
      return 0;
    }
  }

  // Setup estimation options.
  EstimateTriangulationOptions tri_options;
  tri_options.min_tri_angle = DegToRad(options.min_angle);
  tri_options.residual_type =
      TriangulationEstimator::ResidualType::ANGULAR_ERROR;
  tri_options.ransac_options.max_error =
      DegToRad(options.create_max_angle_error);

  // Estimate triangulation.
  Eigen::Vector3d xyz;
  std::vector<char> inlier_mask;
  if (!TriangulateTrack(tri_options, create_corrs_data, inlier_mask, xyz)) {
    return 0;
  }

  // Add inliers to estimated track.
  Track track;
  track.Reserve(create_corrs_data.size());
  for (size_t i = 0; i < inlier_mask.size(); ++i) {
    if (inlier_mask[i]) {
      const CorrData& corr_data = create_corrs_data[i];
      track.AddElement(corr_data.image_id, corr_data.point2D_idx);
    }
  }

  // Add estimated point to reconstruction.
  const size_t track_length = track.Length();
  const point3D_t point3D_id = obs_manager_->AddPoint3D(xyz, track);
  modified_point3D_ids_.insert(point3D_id);

  const size_t kMinRecursiveTrackLength = 3;
  if (create_corrs_data.size() - track_length >= kMinRecursiveTrackLength) {
    return track_length + Create(options, create_corrs_data);
  }

  return track_length;
}

#ifdef COLMAP_CUDA_ENABLED
size_t IncrementalTriangulator::CreateCudaBatch(
    const Options& options,
    const std::vector<std::vector<CorrData>>& tracks) {
  std::vector<std::vector<CorrData>> create_tracks;
  create_tracks.reserve(tracks.size());
  std::vector<CudaTriangulationObservation> observations;
  std::vector<std::uint32_t> offsets(1, 0);

  for (const auto& track : tracks) {
    std::vector<CorrData> create_corrs_data;
    create_corrs_data.reserve(track.size());
    for (const CorrData& corr_data : track) {
      if (!corr_data.point2D->HasPoint3D()) {
        create_corrs_data.push_back(corr_data);
      }
    }
    if (create_corrs_data.size() < 2) continue;
    if (options.ignore_two_view_tracks && create_corrs_data.size() == 2 &&
        correspondence_graph_->IsTwoViewObservation(
            create_corrs_data[0].image_id,
            create_corrs_data[0].point2D_idx)) {
      continue;
    }

    for (const CorrData& corr_data : create_corrs_data) {
      THROW_CHECK_EQ(corr_data.camera->model_id, CameraModelId::kOpenCV);
      THROW_CHECK_EQ(corr_data.camera->params.size(), 8);

      CudaTriangulationObservation observation{};
      const Eigen::Matrix3x4d cam_from_world =
          corr_data.image->CamFromWorld().ToMatrix();
      for (int row = 0; row < 3; ++row) {
        for (int col = 0; col < 4; ++col) {
          observation.cam_from_world[row * 4 + col] =
              cam_from_world(row, col);
        }
      }
      const Eigen::Vector3d projection_center =
          corr_data.image->ProjectionCenter();
      for (int i = 0; i < 3; ++i) {
        observation.projection_center[i] = projection_center(i);
      }
      const Eigen::Vector2d point_normalized =
          corr_data.camera->CamFromImg(corr_data.point2D->xy);
      for (int i = 0; i < 2; ++i) {
        observation.point_normalized[i] = point_normalized(i);
        observation.point_pixel[i] = corr_data.point2D->xy(i);
      }
      for (int i = 0; i < 8; ++i) {
        observation.camera_params[i] = corr_data.camera->params[i];
      }
      observations.push_back(observation);
    }
    create_tracks.push_back(std::move(create_corrs_data));
    offsets.push_back(static_cast<std::uint32_t>(observations.size()));
  }

  if (create_tracks.empty()) return 0;

  CudaTriangulationOptions cuda_options;
  cuda_options.min_tri_angle_radians = DegToRad(options.min_angle);
  cuda_options.max_angular_error_radians =
      DegToRad(options.create_max_angle_error);
  cuda_options.validate_angular_error = true;
  cuda_options.validate_reprojection_error = false;

  std::vector<CudaTriangulationResult> results;
  std::vector<std::uint8_t> inlier_mask;
  TriangulateAndValidateCuda(
      observations, offsets, cuda_options, &results, &inlier_mask);

  size_t num_tris = 0;
  for (size_t track_idx = 0; track_idx < create_tracks.size(); ++track_idx) {
    if (!results[track_idx].valid) continue;

    Track track;
    track.Reserve(create_tracks[track_idx].size());
    for (size_t i = 0; i < create_tracks[track_idx].size(); ++i) {
      const CorrData& corr_data = create_tracks[track_idx][i];
      if (inlier_mask[offsets[track_idx] + i] &&
          !corr_data.point2D->HasPoint3D()) {
        track.AddElement(corr_data.image_id, corr_data.point2D_idx);
      }
    }
    if (track.Length() < 2) continue;

    const Eigen::Vector3d xyz(results[track_idx].xyz[0],
                              results[track_idx].xyz[1],
                              results[track_idx].xyz[2]);
    const point3D_t point3D_id = obs_manager_->AddPoint3D(xyz, track);
    modified_point3D_ids_.insert(point3D_id);
    num_tris += track.Length();
  }
  LOG(INFO) << "CUDA triangulation batch: " << create_tracks.size()
            << " tracks, " << observations.size() << " observations, "
            << num_tris << " accepted observations";
  return num_tris;
}

size_t IncrementalTriangulator::ContinueCudaBatch(
    const Options& options,
    const std::vector<CudaContinuation>& candidates) {
  if (candidates.empty()) return 0;

  std::vector<CudaContinuationCandidate> cuda_candidates;
  cuda_candidates.reserve(candidates.size());
  for (const CudaContinuation& candidate : candidates) {
    THROW_CHECK(reconstruction_.ExistsPoint3D(candidate.point3D_id));
    const Point3D& point3D = reconstruction_.Point3D(candidate.point3D_id);
    const CorrData& corr_data = candidate.observation;
    THROW_CHECK_EQ(corr_data.camera->model_id, CameraModelId::kOpenCV);
    THROW_CHECK_EQ(corr_data.camera->params.size(), 8);

    CudaContinuationCandidate cuda_candidate{};
    const Eigen::Matrix3x4d cam_from_world =
        corr_data.image->CamFromWorld().ToMatrix();
    for (int row = 0; row < 3; ++row) {
      for (int col = 0; col < 4; ++col) {
        cuda_candidate.observation.cam_from_world[row * 4 + col] =
            cam_from_world(row, col);
      }
    }
    const Eigen::Vector3d projection_center =
        corr_data.image->ProjectionCenter();
    for (int i = 0; i < 3; ++i) {
      cuda_candidate.observation.projection_center[i] = projection_center(i);
      cuda_candidate.xyz[i] = point3D.xyz(i);
    }
    const Eigen::Vector2d point_normalized =
        corr_data.camera->CamFromImg(corr_data.point2D->xy);
    for (int i = 0; i < 2; ++i) {
      cuda_candidate.observation.point_normalized[i] = point_normalized(i);
      cuda_candidate.observation.point_pixel[i] = corr_data.point2D->xy(i);
    }
    for (int i = 0; i < 8; ++i) {
      cuda_candidate.observation.camera_params[i] =
          corr_data.camera->params[i];
    }
    cuda_candidates.push_back(cuda_candidate);
  }

  std::vector<std::uint8_t> accepted;
  ValidateContinuationCuda(cuda_candidates,
                          DegToRad(options.continue_max_angle_error),
                          &accepted);

  size_t num_continued = 0;
  for (size_t i = 0; i < candidates.size(); ++i) {
    if (!accepted[i]) continue;
    const CorrData& corr_data = candidates[i].observation;
    // Another candidate in this batch may already have attached this
    // observation through a different under-reconstructed image pair.
    if (corr_data.point2D->HasPoint3D()) continue;
    const TrackElement track_el(corr_data.image_id, corr_data.point2D_idx);
    obs_manager_->AddObservation(candidates[i].point3D_id, track_el);
    modified_point3D_ids_.insert(candidates[i].point3D_id);
    ++num_continued;
  }
  LOG(INFO) << "CUDA continuation batch: " << candidates.size()
            << " candidates, " << num_continued << " accepted observations";
  return num_continued;
}
#endif

size_t IncrementalTriangulator::Continue(
    const Options& options,
    const CorrData& ref_corr_data,
    const std::vector<CorrData>& corrs_data) {
  // No need to continue, if the reference observation is triangulated.
  if (ref_corr_data.point2D->HasPoint3D()) {
    return 0;
  }

  double best_angle_error = std::numeric_limits<double>::max();
  size_t best_idx = std::numeric_limits<size_t>::max();

  for (size_t idx = 0; idx < corrs_data.size(); ++idx) {
    const CorrData& corr_data = corrs_data[idx];
    if (!corr_data.point2D->HasPoint3D()) {
      continue;
    }

    const Point3D& point3D =
        reconstruction_.Point3D(corr_data.point2D->point3D_id);

    const double angle_error =
        CalculateAngularError(ref_corr_data.point2D->xy,
                              point3D.xyz,
                              ref_corr_data.image->CamFromWorld(),
                              *ref_corr_data.camera);
    if (angle_error < best_angle_error) {
      best_angle_error = angle_error;
      best_idx = idx;
    }
  }

  const double max_angle_error = DegToRad(options.continue_max_angle_error);
  if (best_angle_error <= max_angle_error &&
      best_idx != std::numeric_limits<size_t>::max()) {
    const CorrData& corr_data = corrs_data[best_idx];
    const TrackElement track_el(ref_corr_data.image_id,
                                ref_corr_data.point2D_idx);
    obs_manager_->AddObservation(corr_data.point2D->point3D_id, track_el);
    modified_point3D_ids_.insert(corr_data.point2D->point3D_id);
    return 1;
  }

  return 0;
}

size_t IncrementalTriangulator::Merge(const Options& options,
                                      const point3D_t point3D_id) {
  if (!reconstruction_.ExistsPoint3D(point3D_id)) {
    return 0;
  }

  const double max_squared_reproj_error =
      options.merge_max_reproj_error * options.merge_max_reproj_error;

  const auto& point3D = reconstruction_.Point3D(point3D_id);

  for (const auto& track_el : point3D.track.Elements()) {
    const auto corr_range = correspondence_graph_->FindCorrespondences(
        track_el.image_id, track_el.point2D_idx);
    for (const auto* corr = corr_range.beg; corr < corr_range.end; ++corr) {
      const auto& image = reconstruction_.Image(corr->image_id);
      if (!image.HasPose()) {
        continue;
      }

      const Point2D& corr_point2D = image.Point2D(corr->point2D_idx);
      if (!corr_point2D.HasPoint3D() || corr_point2D.point3D_id == point3D_id ||
          merge_trials_[point3D_id].count(corr_point2D.point3D_id) > 0) {
        continue;
      }

      // Try to merge the two 3D points.

      const Point3D& corr_point3D =
          reconstruction_.Point3D(corr_point2D.point3D_id);

      merge_trials_[point3D_id].insert(corr_point2D.point3D_id);
      merge_trials_[corr_point2D.point3D_id].insert(point3D_id);

      // Weighted average of point locations, depending on track length.
      const Eigen::Vector3d merged_xyz =
          (point3D.track.Length() * point3D.xyz +
           corr_point3D.track.Length() * corr_point3D.xyz) /
          (point3D.track.Length() + corr_point3D.track.Length());

      // Count number of inlier track elements of the merged track.
      bool merge_success = true;
      for (const Track* track : {&point3D.track, &corr_point3D.track}) {
        for (const auto test_track_el : track->Elements()) {
          const Image& test_image =
              reconstruction_.Image(test_track_el.image_id);
          const Camera& test_camera = *test_image.CameraPtr();
          const Point2D& test_point2D =
              test_image.Point2D(test_track_el.point2D_idx);
          if (CalculateSquaredReprojectionError(test_point2D.xy,
                                                merged_xyz,
                                                test_image.CamFromWorld(),
                                                test_camera) >
              max_squared_reproj_error) {
            merge_success = false;
            break;
          }
        }
        if (!merge_success) {
          break;
        }
      }

      // Only accept merge if all track elements are inliers.
      if (merge_success) {
        const size_t num_merged =
            point3D.track.Length() + corr_point3D.track.Length();

        const point3D_t merged_point3D_id =
            obs_manager_->MergePoints3D(point3D_id, corr_point2D.point3D_id);

        modified_point3D_ids_.erase(point3D_id);
        modified_point3D_ids_.erase(corr_point2D.point3D_id);
        modified_point3D_ids_.insert(merged_point3D_id);

        // Merge merged 3D point and return, as the original points are
        // deleted.
        const size_t num_merged_recursive = Merge(options, merged_point3D_id);
        if (num_merged_recursive > 0) {
          return num_merged_recursive;
        } else {
          return num_merged;
        }
      }
    }
  }

  return 0;
}

size_t IncrementalTriangulator::Complete(const Options& options,
                                         const point3D_t point3D_id) {
  size_t num_completed = 0;

  if (!reconstruction_.ExistsPoint3D(point3D_id)) {
    return num_completed;
  }

  const double max_squared_reproj_error =
      options.complete_max_reproj_error * options.complete_max_reproj_error;

  const Point3D& point3D = reconstruction_.Point3D(point3D_id);

  std::vector<TrackElement> queue = point3D.track.Elements();

  const int max_transitivity = options.complete_max_transitivity;
  for (int transitivity = 1; transitivity <= max_transitivity; ++transitivity) {
    while (!queue.empty()) {
      const TrackElement queue_elem = queue.back();
      queue.pop_back();

      const auto corr_range = correspondence_graph_->FindCorrespondences(
          queue_elem.image_id, queue_elem.point2D_idx);
      for (const auto* corr = corr_range.beg; corr < corr_range.end; ++corr) {
        const Image& image = reconstruction_.Image(corr->image_id);
        if (!image.HasPose()) {
          continue;
        }

        const Point2D& point2D = image.Point2D(corr->point2D_idx);
        if (point2D.HasPoint3D()) {
          continue;
        }

        const Camera& camera = *image.CameraPtr();
        if (HasCameraBogusParams(options, camera)) {
          continue;
        }

        if (CalculateSquaredReprojectionError(
                point2D.xy, point3D.xyz, image.CamFromWorld(), camera) >
            max_squared_reproj_error) {
          continue;
        }

        // Success, add observation to point track.
        obs_manager_->AddObservation(
            point3D_id, TrackElement(corr->image_id, corr->point2D_idx));
        modified_point3D_ids_.insert(point3D_id);

        // Recursively complete track for this new correspondence.
        if (transitivity < max_transitivity) {
          queue.emplace_back(corr->image_id, corr->point2D_idx);
        }

        num_completed += 1;
      }
    }

    if (queue.empty()) {
      break;
    }
  }

  return num_completed;
}

bool IncrementalTriangulator::HasCameraBogusParams(const Options& options,
                                                   const Camera& camera) {
  const auto it = camera_has_bogus_params_.find(camera.camera_id);
  if (it == camera_has_bogus_params_.end()) {
    const bool has_bogus_params =
        camera.HasBogusParams(options.min_focal_length_ratio,
                              options.max_focal_length_ratio,
                              options.max_extra_param);
    camera_has_bogus_params_.emplace(camera.camera_id, has_bogus_params);
    return has_bogus_params;
  } else {
    return it->second;
  }
}

std::ostream& operator<<(std::ostream& stream,
                         const IncrementalTriangulator& triangulator) {
  stream << "IncrementalTriangulator(reconstruction="
         << triangulator.reconstruction_ << ", correspondence_graph=";
  if (triangulator.correspondence_graph_ == nullptr) {
    stream << "null";
  } else {
    stream << *triangulator.correspondence_graph_;
  }
  stream << ")";
  return stream;
}

}  // namespace colmap
