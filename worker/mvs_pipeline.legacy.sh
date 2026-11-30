#!/usr/bin/env bash
set -euo pipefail

WS="$1"
RESUME="${2:-features}"
case "$RESUME" in
  features|matching|mapping|undistort|interface|densify|reconstruct|refine|texture) ;;
  *) echo "Unknown resume stage: $RESUME" >&2; exit 2 ;;
esac
mkdir -p "$WS/images" "$WS/colmap/sparse" "$WS/undistorted" "$WS/mvs"
exec >> "$WS/inference.log" 2>&1
cd "$WS"
if [ -f "$WS/result.json" ]; then
  mv "$WS/result.json" "$WS/result.previous.$(date +%s).json"
fi
stage=prepare
started=$(date +%s)
TIMINGS="$WS/timings.jsonl"
: > "$TIMINGS"
write_status() {
  stage="$1"
  local status="${2:-running}"
  local message="${3:-}"
  printf '{"stage":"%s","status":"%s","startedAt":%s,"elapsedSeconds":%s,"message":"%s"}\n' \
    "$stage" "$status" "$started" "$(($(date +%s)-started))" "$message" > "$WS/progress.json.tmp"
  mv "$WS/progress.json.tmp" "$WS/progress.json"
}
run_stage() {
  local next="$1"
  local log="$2"
  local stage_started stage_finished code
  shift 2
  if [ "$next" = "$RESUME" ]; then RESUME=""; fi
  if [ -n "$RESUME" ]; then return 0; fi
  write_status "$next"
  stage_started=$(date +%s)
  set +e
  "$@" 2>&1 | tee -a "$log"
  code=${PIPESTATUS[0]}
  set -e
  stage_finished=$(date +%s)
  printf '{"stage":"%s","startedAt":%s,"finishedAt":%s,"elapsedSeconds":%s,"exitCode":%s}\n' \
    "$next" "$stage_started" "$stage_finished" "$((stage_finished-stage_started))" "$code" >> "$TIMINGS"
  return "$code"
}
on_exit() {
  code=$?
  if [ "$code" -ne 0 ]; then
    elapsed="$(($(date +%s)-started))"
    failure="failed"
    detail="Stage failed with exit code $code"
    if [ "$code" -eq 124 ] || [ "$code" -eq 137 ]; then
      failure="timeout"
      detail="Stage exceeded its configured time limit"
    fi
    printf '{"status":"%s","stage":"%s","exitCode":%s,"elapsedSeconds":%s}\n' \
      "$failure" "$stage" "$code" "$elapsed" > "$WS/result.json.tmp"
    mv "$WS/result.json.tmp" "$WS/result.json"
    write_status "$stage" "$failure" "$detail"
  fi
}
trap on_exit EXIT
unzip -oq "$WS/source.zip" -d "$WS/images"
# Keep every source file. BlendedMVS "_masked" files are alpha masks, not
# additional cameras; move them aside instead of deleting them.
mkdir -p "$WS/masks"
find "$WS/images" -type f -name '*_masked.jpg' -exec mv {} "$WS/masks/" \;

COLMAP=/usr/local/bin/colmap-cuda
MVS=/root/openMVS-2/build-linux/bin
export LD_LIBRARY_PATH=/usr/local/cuda-11.8/lib64:${LD_LIBRARY_PATH:-}
export CUDA_VISIBLE_DEVICES="${CUDA_VISIBLE_DEVICES:-0}"
# Keep every CUDA-capable subprocess on the selected GPU. COLMAP mapper,
# undistortion, InterfaceCOLMAP and the small GLB validators are CPU-only in
# these builds; forcing them to GPU would be misleading and can break them.
export OMP_NUM_THREADS="${OMP_NUM_THREADS:-10}"
export MKL_NUM_THREADS="${MKL_NUM_THREADS:-10}"
export OPENBLAS_NUM_THREADS="${OPENBLAS_NUM_THREADS:-10}"
if command -v nvidia-smi >/dev/null 2>&1; then
  nvidia-smi -L | tee -a "$WS/inference.log"
else
  echo "WARNING: nvidia-smi unavailable; CUDA execution cannot be verified" >&2
fi
CUDA_DEVICE="${SF_MVS_CUDA_DEVICE:-0}"
REFINE_DEVICE="${SF_REFINE_DEVICE:-0}"
TEXTURE_DEVICE="${SF_TEXTURE_DEVICE:-0}"
# Internal resolution ceiling of the pipeline. These caps exist for memory and
# runtime, not quality; keep them at or above the input resolution so the
# pipeline never discards pixels the capture actually has.
UNDISTORT_MAX_SIZE="${SF_UNDISTORT_MAX_SIZE:-2048}"
DENSIFY_MAX_RESOLUTION="${SF_DENSIFY_MAX_RESOLUTION:-2048}"
SIFT_MAX_SIZE="${SF_SIFT_MAX_SIZE:-3072}"
LOCAL_SEAM_LEVELING="${SF_LOCAL_SEAM_LEVELING:-0}"
GPU_RECONSTRUCT="${SF_GPU_RECONSTRUCT:-1}"
GPU_RESOLUTION="${SF_GPU_RESOLUTION:-512}"
# Hole closing and smoothing for the standard ReconstructMesh path. A small
# close-holes threshold seals sampling pinholes that disconnect surface regions
# without sealing real openings such as doors and windows.
CLOSE_HOLES="${SF_CLOSE_HOLES:-0}"
SMOOTH="${SF_SMOOTH:-0}"
# Dense-cloud robustness: fusing more views per point trades a little density
# for fewer spurious points, which reduces fragmented reconstruction islands.
FUSE_VIEWS="${SF_FUSE_VIEWS:-3}"
GLOBAL_SEAM_LEVELING="${SF_GLOBAL_SEAM_LEVELING:-1}"
if [ "$GPU_RECONSTRUCT" = "1" ]; then
  # OpenMVS's CUDA texture seam solver is unstable on Surface Nets meshes.
  GLOBAL_SEAM_LEVELING=0
fi
TEXTURE_TIMEOUT_SECONDS="${SF_TEXTURE_TIMEOUT_SECONDS:-1200}"
# RefineMesh has a long CPU-only topology finalization phase after its CUDA
# iterations. Keep the fast UE-candidate path enabled by default; set
# SF_ENABLE_REFINE=1 only for a deliberate high-quality refinement run.
ENABLE_REFINE="${SF_ENABLE_REFINE:-0}"

run_stage features "$WS/colmap/features.log" $COLMAP feature_extractor --database_path "$WS/colmap/database.db" \
  --image_path "$WS/images" --ImageReader.camera_model OPENCV \
  --SiftExtraction.use_gpu 1 --SiftExtraction.max_image_size "$SIFT_MAX_SIZE"
run_stage matching "$WS/colmap/matches.log" $COLMAP exhaustive_matcher --database_path "$WS/colmap/database.db" \
  --SiftMatching.use_gpu 1
run_stage mapping "$WS/colmap/mapper.log" $COLMAP mapper --database_path "$WS/colmap/database.db" \
  --image_path "$WS/images" --output_path "$WS/colmap/sparse" \
  --Mapper.ba_use_gpu 1 --Mapper.ba_gpu_index "$CUDA_DEVICE" \
  --Mapper.init_min_num_inliers 30 --Mapper.abs_pose_min_num_inliers 15 \
  --Mapper.init_max_error 8 --Mapper.filter_max_reproj_error 8

MODEL=$(python3 - "$WS/colmap/sparse" <<'PY'
import pathlib, struct, sys
models = []
for path in pathlib.Path(sys.argv[1]).glob("*/images.bin"):
    with path.open("rb") as stream:
        count = struct.unpack("<Q", stream.read(8))[0]
    models.append((count, str(path.parent)))
if not models:
    print("")
else:
    print(max(models)[1])
PY
)
if [ -n "$MODEL" ]; then
  run_stage undistort "$WS/colmap/undistort.log" $COLMAP image_undistorter --image_path "$WS/images" \
    --input_path "$MODEL" --output_path "$WS/undistorted" \
    --output_type COLMAP --max_image_size "$UNDISTORT_MAX_SIZE"
else
  echo "No sparse model available; skipping undistort (only valid when resuming past it)" | tee -a "$WS/colmap/undistort.log"
  if [ "$RESUME" = "undistort" ]; then RESUME=""; fi
  write_status "undistort" "skipped" "sparse model absent; undistort skipped"
fi

run_stage interface "$WS/mvs/interface.log" "$MVS/InterfaceCOLMAP" -i "$WS/undistorted" \
  -o "$WS/mvs/scene.mvs" --image-folder "$WS/undistorted/images"
  run_stage densify "$WS/mvs/densify.log" "$MVS/DensifyPointCloud" -i "$WS/mvs/scene.mvs" \
    -o "$WS/mvs/scene_dense.mvs" --cuda-device "$CUDA_DEVICE" --max-resolution "$DENSIFY_MAX_RESOLUTION" \
    --number-views 8 --number-views-fuse "$FUSE_VIEWS"
if [ "$GPU_RECONSTRUCT" = "1" ]; then
  run_stage reconstruct "$WS/mvs/reconstruct.log" /root/gpu_reconstruct \
    "$WS/mvs/scene_dense.ply" "$WS/mvs/scene_mesh.ply" "$GPU_RESOLUTION"
  "$MVS/InjectMesh" "$WS/mvs/scene_dense.mvs" "$WS/mvs/scene_mesh.ply" \
    "$WS/mvs/scene_mesh.mvs" >> "$WS/mvs/reconstruct.log" 2>&1
else
  run_stage reconstruct "$WS/mvs/reconstruct.log" "$MVS/ReconstructMesh" -i "$WS/mvs/scene_dense.mvs" \
    -o "$WS/mvs/scene_mesh.ply" --cuda-device "$CUDA_DEVICE" --export-type ply \
    --remove-spurious 5 --remove-spikes 1 --close-holes "$CLOSE_HOLES" --smooth "$SMOOTH" \
    --free-space-support 1 --target-face-num 3000000 --min-point-distance 0.8
fi
if [ "$ENABLE_REFINE" = "1" ]; then
  run_stage refine "$WS/mvs/refine.log" "$MVS/RefineMesh" -i "$WS/mvs/scene_mesh.mvs" \
    -o "$WS/mvs/scene_refined.ply" --cuda-device "$REFINE_DEVICE" --cuda-finalize 1 \
    --close-holes 0 --decimate 0.5 --ensure-edge-size 0 --max-face-area 8 \
    --scales 1 --max-views 2 --reduce-memory 1
  TEXTURE_INPUT="$WS/mvs/scene_refined.mvs"
else
  if [ "$RESUME" = "refine" ]; then RESUME=""; fi
  write_status "refine"
  printf '%s\n' "RefineMesh skipped (SF_ENABLE_REFINE=${ENABLE_REFINE}); using reconstructed mesh directly" \
    | tee -a "$WS/mvs/refine.log"
  TEXTURE_INPUT="$WS/mvs/scene_mesh.mvs"
fi
run_stage texture "$WS/mvs/texture.log" timeout --signal=TERM --kill-after=30s \
  "${TEXTURE_TIMEOUT_SECONDS}s" "$MVS/TextureMesh" -i "$TEXTURE_INPUT" \
  -o "$WS/mvs/mesh_unfiltered.glb" --export-type glb --cuda-device "$TEXTURE_DEVICE" \
  --close-holes 0 --global-seam-leveling "$GLOBAL_SEAM_LEVELING" --local-seam-leveling "$LOCAL_SEAM_LEVELING" \
  --outlier-threshold 0.06 --empty-color 16744231

test -s "$WS/mvs/mesh_unfiltered.glb"
write_status postprocess
# The postprocess workers normally arrive via the runner; copy them from the
# shared install so manually created workspaces work the same way.
for worker in embed_texture.py filter_glb_components.py orient_glb.py; do
  [ -f "$WS/$worker" ] || cp "/root/spatialforge-rebuild/$worker" "$WS/$worker"
done
/root/miniforge3/envs/sf/bin/python "$WS/embed_texture.py" \
  "$WS/mvs/mesh_unfiltered.glb" "$WS/mvs/mesh_unfiltered.png"
/root/miniforge3/envs/sf/bin/python "$WS/filter_glb_components.py" \
  "$WS/mvs/mesh_unfiltered.glb" "$WS/mvs/mesh.glb" "$WS/component-report.json" \
  $([ "$GPU_RECONSTRUCT" = "1" ] && echo "--preserve-components")
/root/miniforge3/envs/sf/bin/python "$WS/orient_glb.py" "$WS/mvs/mesh.glb"
/root/miniforge3/envs/sf/bin/python "$WS/inspect_asset.py" \
  "$WS/mvs/mesh.glb" "$WS/quality-report.json"
cat > "$WS/result.json" <<EOF
{"schemaVersion":1,"qualityTier":"mvs-candidate","qualityStatus":"needs_review","model":"COLMAP+OpenMVS","execution":"remote","mesh":"mesh.glb","scaleCalibrated":false,"ueValidated":false,"collision":null,"lods":[],"status":"completed","elapsedSeconds":$(($(date +%s)-started))}
EOF
write_status completed completed "Asset generation completed"
