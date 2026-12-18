#!/usr/bin/env bash
# Multi-view reconstruction: COLMAP SfM -> OpenMVS densify/mesh/refine/texture.
#
# Profiles (SF_PROFILE):
#   quality (default) - standard Delaunay/graph-cut meshing, RefineMesh on,
#                       full-resolution depth maps, strict SfM with a measured
#                       fallback, seam leveling on. Slower, higher fidelity.
#   fast              - the previous defaults: Surface Nets at SF_GPU_RESOLUTION,
#                       no refinement, 2048 px caps, loose SfM thresholds.
# Every individual knob below can still be overridden by its SF_* variable.
set -euo pipefail

# COLMAP ships a Qt-linked binary on some hosts; without a display it aborts
# with SIGABRT before extracting a single feature. Keep every Qt consumer
# headless so a GUI build degrades to CLI behaviour instead of dying.
export QT_QPA_PLATFORM="${QT_QPA_PLATFORM:-offscreen}"
export QT_LOGGING_RULES="${QT_LOGGING_RULES:-*.debug=false}"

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
WARNINGS="$WS/warnings.txt"
: > "$TIMINGS"
: > "$WARNINGS"
warn() { echo "WARNING: $*"; printf '%s\n' "$*" >> "$WARNINGS"; }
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

# Resolve the toolchain instead of hard-coding one host's layout.
#   SF_COLMAP / SF_MVS_DIR / SF_PYTHON override anything below.
# Prefer the CLI-only CUDA build: /usr/local/bin/colmap-cuda is Qt-linked on
# host A and aborts headless (exit 134) before feature extraction starts.
if [ -n "${SF_COLMAP:-}" ]; then
  COLMAP="$SF_COLMAP"
elif [ -x /opt/colmap-cuda/bin/colmap ]; then
  COLMAP=/opt/colmap-cuda/bin/colmap
elif [ -x /usr/local/bin/colmap-cuda ]; then
  COLMAP=/usr/local/bin/colmap-cuda
else
  COLMAP="$(command -v colmap || echo /usr/bin/colmap)"
fi
if [ -n "${SF_MVS_DIR:-}" ]; then
  MVS="$SF_MVS_DIR"
elif [ -d /root/openMVS-2/build-linux/bin ]; then
  MVS=/root/openMVS-2/build-linux/bin
else
  MVS="$(dirname "$(command -v DensifyPointCloud 2>/dev/null || echo /usr/local/bin/DensifyPointCloud)")"
fi
if [ -n "${SF_PYTHON:-}" ] && [ -x "${SF_PYTHON}" ]; then
  PY="$SF_PYTHON"
elif [ -x /root/miniforge3/envs/sf/bin/python ]; then
  PY=/root/miniforge3/envs/sf/bin/python
elif [ -x /opt/wm/venv/bin/python ]; then
  PY=/opt/wm/venv/bin/python
else
  PY=python3
fi
for cuda_dir in /usr/local/cuda-12.8/lib64 /usr/local/cuda-12.6/lib64 /usr/local/cuda-12.4/lib64 /usr/local/cuda-11.8/lib64; do
  [ -d "$cuda_dir" ] && export LD_LIBRARY_PATH="$cuda_dir:${LD_LIBRARY_PATH:-}" && break
done
# Hosts with the apt (non-CUDA) COLMAP build reject --use_gpu 1: the A server
# (RTX 3080, apt colmap 3.7) runs this pipeline with SF_COLMAP_GPU=0 and the
# CUDA-capable hosts keep the default.
COLMAP_GPU="${SF_COLMAP_GPU:-1}"
export CUDA_VISIBLE_DEVICES="${CUDA_VISIBLE_DEVICES:-0}"
# Keep every CUDA-capable subprocess on the selected GPU. COLMAP mapper,
# undistortion, InterfaceCOLMAP and the small GLB validators are CPU-only in
# these builds; forcing them to GPU would be misleading and can break them.
export OMP_NUM_THREADS="${OMP_NUM_THREADS:-10}"
export MKL_NUM_THREADS="${MKL_NUM_THREADS:-10}"
export OPENBLAS_NUM_THREADS="${OPENBLAS_NUM_THREADS:-10}"
echo "toolchain: COLMAP=$COLMAP MVS=$MVS PY=$PY COLMAP_GPU=$COLMAP_GPU"
if command -v nvidia-smi >/dev/null 2>&1; then
  nvidia-smi -L | tee -a "$WS/inference.log"
else
  echo "WARNING: nvidia-smi unavailable; CUDA execution cannot be verified" >&2
fi

# ---------- option probing ----------
# Only pass options the installed binaries actually accept, so a build that
# lacks one degrades to its default instead of failing the whole job.
declare -A HELP_CACHE=()
has_opt() {
  local opt="$1"; shift
  local key="$*"
  if [ -z "${HELP_CACHE[$key]+x}" ]; then
    HELP_CACHE[$key]="$("$@" --help 2>&1 || true)"
  fi
  grep -q -- "$opt" <<< "${HELP_CACHE[$key]}"
}

# ---------- profile ----------
PROFILE="${SF_PROFILE:-quality}"
case "$PROFILE" in
  quality)
    D_GPU_RECONSTRUCT=0; D_ENABLE_REFINE=1; D_MAXSIZE=3072; D_REFINE_DECIMATE=1.0; D_CLOSE_HOLES=20; D_TEXTURE_OUTLIER=0.04
    D_GLOBAL_SEAM=1; D_LOCAL_SEAM=1; D_STRICT_SFM=1 ;;
  fast)
    D_GPU_RECONSTRUCT=1; D_ENABLE_REFINE=0; D_MAXSIZE=2048; D_REFINE_DECIMATE=0.7; D_CLOSE_HOLES=0; D_TEXTURE_OUTLIER=0.06
    D_GLOBAL_SEAM=1; D_LOCAL_SEAM=0; D_STRICT_SFM=0 ;;
  *) echo "Unknown SF_PROFILE: $PROFILE" >&2; exit 2 ;;
esac

CUDA_DEVICE="${SF_MVS_CUDA_DEVICE:-0}"
REFINE_DEVICE="${SF_REFINE_DEVICE:-0}"
TEXTURE_DEVICE="${SF_TEXTURE_DEVICE:-0}"
# Internal resolution ceiling. Keep at or above the capture resolution so the
# pipeline never discards pixels the photos actually have.
SIFT_MAX_SIZE="${SF_SIFT_MAX_SIZE:-3072}"
UNDISTORT_MAX_SIZE="${SF_UNDISTORT_MAX_SIZE:-$D_MAXSIZE}"
DENSIFY_MAX_RESOLUTION="${SF_DENSIFY_MAX_RESOLUTION:-$D_MAXSIZE}"
# OpenMVS DensifyPointCloud defaults to resolution-level 1 (half-size depth
# maps). Level 0 keeps full resolution up to DENSIFY_MAX_RESOLUTION.
DENSIFY_RESOLUTION_LEVEL="${SF_DENSIFY_RESOLUTION_LEVEL:-$([ "$PROFILE" = quality ] && echo 0 || echo 1)}"
GPU_RECONSTRUCT="${SF_GPU_RECONSTRUCT:-$D_GPU_RECONSTRUCT}"
GPU_RESOLUTION="${SF_GPU_RESOLUTION:-512}"
CLOSE_HOLES="${SF_CLOSE_HOLES:-$D_CLOSE_HOLES}"
REFINE_DECIMATE="${SF_REFINE_DECIMATE:-$D_REFINE_DECIMATE}"
TEXTURE_OUTLIER="${SF_TEXTURE_OUTLIER:-$D_TEXTURE_OUTLIER}"
MESH_REPAIR="${SF_MESH_REPAIR:-1}"
SMOOTH="${SF_SMOOTH:-0}"
FUSE_VIEWS="${SF_FUSE_VIEWS:-3}"
# Neighbour views sampled per depth estimate. 8 is OpenMVS default; fewer
# views trade a little occlusion robustness for a large speed-up.
DENSIFY_VIEWS="${SF_DENSIFY_VIEWS:-8}"
# Refinement pyramid levels (2 = coarse+fine, 1 = coarse only).
REFINE_SCALES="${SF_REFINE_SCALES:-2}"
ENABLE_REFINE="${SF_ENABLE_REFINE:-$D_ENABLE_REFINE}"
REFINE_TIMEOUT_SECONDS="${SF_REFINE_TIMEOUT_SECONDS:-3600}"
GLOBAL_SEAM_LEVELING="${SF_GLOBAL_SEAM_LEVELING:-$D_GLOBAL_SEAM}"
LOCAL_SEAM_LEVELING="${SF_LOCAL_SEAM_LEVELING:-$D_LOCAL_SEAM}"
if [ "$GPU_RECONSTRUCT" = "1" ]; then
  # OpenMVS's CUDA texture seam solver is unstable on Surface Nets meshes.
  GLOBAL_SEAM_LEVELING=0
fi
TEXTURE_TIMEOUT_SECONDS="${SF_TEXTURE_TIMEOUT_SECONDS:-1200}"
STRICT_SFM="${SF_STRICT_SFM:-$D_STRICT_SFM}"
# Below this registered-image ratio the strict SfM pass is retried loose.
MIN_REG_RATIO="${SF_MIN_REG_RATIO:-0.8}"

# ---------- disk guard ----------
# Dense depth maps are the largest intermediate product (one depth, normal and
# confidence map per registered image). If the host is nearly full, halve the
# depth resolution instead of dying halfway through densification and leaving a
# multi-gigabyte partial scene behind.
AVAIL_KB=$(df -Pk "$WS" | awk 'NR==2 {print $4}')
if [ -n "$AVAIL_KB" ] && [ "$AVAIL_KB" -lt 5000000 ] && [ "$DENSIFY_RESOLUTION_LEVEL" = "0" ]; then
  echo "disk guard: only $((AVAIL_KB / 1024)) MB free; densifying at resolution level 1" >> "$WS/disk-guard.log"
  DENSIFY_RESOLUTION_LEVEL=1
fi

# ---------- camera model sharing ----------
# One shared intrinsic model when every photo comes from the same camera body,
# lens focal length and image size. Sharing intrinsics across views is the
# single biggest stabiliser of calibration (and therefore of every later stage).
SINGLE_CAMERA="${SF_SINGLE_CAMERA:-auto}"
if [ "$SINGLE_CAMERA" = "auto" ]; then
  SINGLE_CAMERA=$("$PY" - "$WS/images" <<'PY'
import pathlib, sys
try:
    from PIL import Image
except ImportError:
    print(0); sys.exit()
keys = set()
for p in pathlib.Path(sys.argv[1]).rglob("*"):
    if p.suffix.lower() not in (".jpg", ".jpeg", ".png", ".tif", ".tiff"):
        continue
    try:
        with Image.open(p) as im:
            ex = im.getexif()
            try:
                focal = ex.get_ifd(0x8769).get(37386)
            except Exception:
                focal = None
            keys.add((im.size, ex.get(271), ex.get(272), str(focal)))
    except Exception:
        print(0); sys.exit()
    if len(keys) > 1:
        print(0); sys.exit()
print(1 if len(keys) == 1 else 0)
PY
)
fi
case "$SINGLE_CAMERA" in 0|1) ;; *) SINGLE_CAMERA=0 ;; esac
INPUT_IMAGES=$(find "$WS/images" -type f \( -iname '*.jpg' -o -iname '*.jpeg' -o -iname '*.png' -o -iname '*.tif' -o -iname '*.tiff' \) | wc -l)

cat > "$WS/pipeline-config.json" <<EOF
{"profile":"$PROFILE","inputImages":$INPUT_IMAGES,"singleCamera":$SINGLE_CAMERA,"strictSfm":$STRICT_SFM,
 "siftMaxSize":$SIFT_MAX_SIZE,"undistortMaxSize":$UNDISTORT_MAX_SIZE,"densifyMaxResolution":$DENSIFY_MAX_RESOLUTION,
 "densifyResolutionLevel":$DENSIFY_RESOLUTION_LEVEL,"singleComponent":${SF_SINGLE_COMPONENT:-0},"gpuReconstruct":$GPU_RECONSTRUCT,"gpuResolution":$GPU_RESOLUTION,
 "enableRefine":$ENABLE_REFINE,"globalSeamLeveling":$GLOBAL_SEAM_LEVELING,"localSeamLeveling":$LOCAL_SEAM_LEVELING}
EOF
cat "$WS/pipeline-config.json"

# ---------- SfM ----------
run_stage features "$WS/colmap/features.log" $COLMAP feature_extractor --database_path "$WS/colmap/database.db" \
  --image_path "$WS/images" --ImageReader.camera_model OPENCV --ImageReader.single_camera "$SINGLE_CAMERA" \
  --SiftExtraction.use_gpu "$COLMAP_GPU" --SiftExtraction.max_image_size "$SIFT_MAX_SIZE"

MATCH_EXTRA=()
# Guided matching re-searches correspondences under the verified epipolar
# geometry: more inliers on repetitive facades and weak texture.
if has_opt guided_matching $COLMAP exhaustive_matcher; then
  MATCH_EXTRA+=(--SiftMatching.guided_matching 1)
fi
run_stage matching "$WS/colmap/matches.log" $COLMAP exhaustive_matcher --database_path "$WS/colmap/database.db" \
  --SiftMatching.use_gpu "$COLMAP_GPU" "${MATCH_EXTRA[@]}"

MAPPER_STRICT=(--Mapper.init_min_num_inliers 100 --Mapper.abs_pose_min_num_inliers 30
  --Mapper.init_max_error 4 --Mapper.filter_max_reproj_error 4)
MAPPER_LOOSE=(--Mapper.init_min_num_inliers 30 --Mapper.abs_pose_min_num_inliers 15
  --Mapper.init_max_error 8 --Mapper.filter_max_reproj_error 8)
if [ "$STRICT_SFM" = "1" ]; then MAPPER_FIRST=("${MAPPER_STRICT[@]}"); else MAPPER_FIRST=("${MAPPER_LOOSE[@]}"); fi
MAPPER_GPU_EXTRA=()
# COLMAP builds differ: Debian's mapper may not expose bundle-adjustment GPU
# flags at all. Only pass options that this installed binary actually supports.
if has_opt --Mapper.ba_use_gpu "$COLMAP" mapper; then
  MAPPER_GPU_EXTRA+=(--Mapper.ba_use_gpu "$COLMAP_GPU")
  if [ "$COLMAP_GPU" = "1" ] && has_opt --Mapper.ba_gpu_index "$COLMAP" mapper; then
    MAPPER_GPU_EXTRA+=(--Mapper.ba_gpu_index "$CUDA_DEVICE")
  fi
fi

# Prints "<registered images> <model dir>" of the largest model under the dirs.
best_model() {
  python3 - "$@" <<'PY'
import pathlib, struct, sys
models = []
for root in sys.argv[1:]:
    for path in pathlib.Path(root).glob("*/images.bin"):
        with path.open("rb") as stream:
            count = struct.unpack("<Q", stream.read(8))[0]
        models.append((count, str(path.parent)))
print(*max(models)) if models else print(0, "")
PY
}

SFM_MODE="$([ "$STRICT_SFM" = 1 ] && echo strict || echo loose)"
MAPPING_FAILED=0
run_stage mapping "$WS/colmap/mapper.log" $COLMAP mapper --database_path "$WS/colmap/database.db" \
  --image_path "$WS/images" --output_path "$WS/colmap/sparse" \
  "${MAPPER_GPU_EXTRA[@]}" "${MAPPER_FIRST[@]}" || MAPPING_FAILED=1
if [ -z "$RESUME" ] && [ "$STRICT_SFM" = "1" ]; then
  read -r REG _ <<< "$(best_model "$WS/colmap/sparse")"
  if [ "$MAPPING_FAILED" = "1" ] || [ "$INPUT_IMAGES" -eq 0 ] || \
     ! awk -v r="$REG" -v n="$INPUT_IMAGES" -v t="$MIN_REG_RATIO" 'BEGIN{exit !(r >= n*t)}'; then
    warn "strict SfM registered ${REG}/${INPUT_IMAGES} images; retrying with loose thresholds"
    mkdir -p "$WS/colmap/sparse_loose"
    run_stage mapping "$WS/colmap/mapper_loose.log" $COLMAP mapper --database_path "$WS/colmap/database.db" \
      --image_path "$WS/images" --output_path "$WS/colmap/sparse_loose" \
      "${MAPPER_GPU_EXTRA[@]}" "${MAPPER_LOOSE[@]}"
    read -r REG_LOOSE _ <<< "$(best_model "$WS/colmap/sparse_loose")"
    # Loose thresholds admit worse poses: only accept them for a real gain.
    if awk -v a="$REG_LOOSE" -v b="$REG" 'BEGIN{exit !(a >= b*1.1 && a > b)}'; then
      SFM_MODE=loose-fallback
      warn "using loose SfM model (${REG_LOOSE} vs ${REG} registered); expect lower pose accuracy"
    else
      rm -rf "$WS/colmap/sparse_loose"
    fi
  fi
elif [ "$MAPPING_FAILED" = "1" ]; then
  exit 1
fi

read -r REG_IMAGES MODEL <<< "$(best_model "$WS/colmap/sparse" "$WS/colmap/sparse_loose")"
SELECTED_SFM=""
if [ -n "$MODEL" ]; then
  SELECTED_SFM=$(basename "$(dirname "$MODEL")")
  $COLMAP model_analyzer --path "$MODEL" > "$WS/colmap/model_analyzer.txt" 2>&1 || true
  "$PY" - "$WS/colmap/model_analyzer.txt" "$INPUT_IMAGES" "$SFM_MODE" "$WS/sfm-report.json" "$SINGLE_CAMERA" <<'PY'
import json, re, sys
text = open(sys.argv[1], errors="replace").read()
def grab(label, cast=float):
    m = re.search(label + r"\s*:\s*([0-9.]+)", text)
    return cast(m.group(1)) if m else None
reg = grab("Registered images", int)
total = int(sys.argv[2])
report = {
    "mode": sys.argv[3], "inputImages": total, "registeredImages": reg,
    "singleCamera": int(sys.argv[5]),
    "registeredRatio": round(reg / total, 3) if reg and total else None,
    "points3D": grab("Points", int), "meanTrackLength": grab("Mean track length"),
    "meanObservationsPerImage": grab("Mean observations per image"),
    "meanReprojectionErrorPx": grab("Mean reprojection error"),
}
json.dump(report, open(sys.argv[4], "w"), indent=2)
print(json.dumps(report))
PY
  "$PY" - "$WS/sfm-report.json" "$SELECTED_SFM" "$SFM_MODE" "$MODEL" <<'PY'
import json, pathlib, sys
p=pathlib.Path(sys.argv[1]); d=json.loads(p.read_text()) if p.exists() else {}
d.update(selectedSparseModel=sys.argv[2], mode=sys.argv[3], selectedModelPath=sys.argv[4])
d["acceptedForDense"] = (d.get("registeredRatio", 0) >= 0.80 and d.get("meanTrackLength", 0) >= 2.5 and d.get("meanReprojectionErrorPx", 99) <= 2.0) if d.get("singleCamera") else True
p.write_text(json.dumps(d, indent=2)); print(json.dumps(d))
PY
  if ! "$PY" -c 'import json,sys; d=json.load(open(sys.argv[1])); raise SystemExit(0 if d.get("acceptedForDense") else 1)' "$WS/sfm-report.json"; then
    warn "selected SfM model below quality gate; skip dense reconstruction"
    exit 4
  fi
  REG_RATIO_OK=$(awk -v r="$REG_IMAGES" -v n="$INPUT_IMAGES" 'BEGIN{print (n>0 && r >= n*0.5) ? 1 : 0}')
  [ "$REG_RATIO_OK" = 1 ] || warn "only ${REG_IMAGES}/${INPUT_IMAGES} images registered; coverage will be incomplete"
  run_stage undistort "$WS/colmap/undistort.log" $COLMAP image_undistorter --image_path "$WS/images" \
    --input_path "$MODEL" --output_path "$WS/undistorted" \
    --output_type COLMAP --max_image_size "$UNDISTORT_MAX_SIZE"
else
  echo "No sparse model available; skipping undistort (only valid when resuming past it)" | tee -a "$WS/colmap/undistort.log"
  if [ "$RESUME" = "undistort" ]; then RESUME=""; fi
  write_status "undistort" "skipped" "sparse model absent; undistort skipped"
fi

# ---------- dense ----------
AVAIL_KB=$(df -Pk "$WS" | awk 'NR==2 {print $4}')
if [ -n "$AVAIL_KB" ] && [ "$DENSIFY_RESOLUTION_LEVEL" = "0" ]; then
  if [ "$INPUT_IMAGES" -le 30 ] && [ "$DENSIFY_MAX_RESOLUTION" -le 1024 ] && [ "$AVAIL_KB" -ge 2000000 ]; then
    echo "disk guard: compact <=1024px 25-view set fits full-resolution depth" >> "$WS/disk-guard.log"
  elif [ "$AVAIL_KB" -lt 5000000 ]; then
    echo "disk guard: only $((AVAIL_KB / 1024)) MB free; densifying at level 1" >> "$WS/disk-guard.log"
    DENSIFY_RESOLUTION_LEVEL=1
  fi
fi
run_stage interface "$WS/mvs/interface.log" "$MVS/InterfaceCOLMAP" -i "$WS/undistorted" \
  -o "$WS/mvs/scene.mvs" --image-folder "$WS/undistorted/images"
DENSIFY_EXTRA=()
if has_opt --resolution-level "$MVS/DensifyPointCloud"; then
  DENSIFY_EXTRA+=(--resolution-level "$DENSIFY_RESOLUTION_LEVEL")
fi
# CPU-only OpenMVS builds reject --cuda-device (and every other CUDA flag);
# probe each tool and only pass what it understands.
MVS_CUDA=()
if has_opt --cuda-device "$MVS/DensifyPointCloud"; then
  MVS_CUDA+=(--cuda-device "$CUDA_DEVICE")
fi
run_stage densify "$WS/mvs/densify.log" "$MVS/DensifyPointCloud" -i "$WS/mvs/scene.mvs" \
  -o "$WS/mvs/scene_dense.mvs" "${MVS_CUDA[@]}" --max-resolution "$DENSIFY_MAX_RESOLUTION" \
  --number-views "$DENSIFY_VIEWS" --number-views-fuse "$FUSE_VIEWS" "${DENSIFY_EXTRA[@]}"

# Four diffusion "views" can pass camera calibration yet still disagree about
# geometry; OpenMVS then fuses nothing and ReconstructMesh segfaults on an
# empty scene. Stop here with a diagnosable stage instead of a crash.
# Only check when densify actually ran this pass (resume skips earlier stages).
DENSE_LINE=$(grep -E 'Densifying point-cloud completed: [0-9]+ points' "$WS/mvs/densify.log" \
  | tail -1 || true)
if [ -n "$DENSE_LINE" ]; then
  DENSE_POINTS=$(printf '%s' "$DENSE_LINE" | grep -oE '[0-9]+' | head -1)
  if [ "${DENSE_POINTS:-0}" -eq 0 ]; then
    echo "ERROR: dense fusion produced 0 points; the input views do not share consistent geometry" \
      | tee -a "$WS/mvs/densify.log"
    exit 3
  fi
fi

# ---------- mesh ----------
if [ "$GPU_RECONSTRUCT" = "1" ]; then
  run_stage reconstruct "$WS/mvs/reconstruct.log" /root/gpu_reconstruct \
    "$WS/mvs/scene_dense.ply" "$WS/mvs/scene_mesh.ply" "$GPU_RESOLUTION"
  "$MVS/InjectMesh" "$WS/mvs/scene_dense.mvs" "$WS/mvs/scene_mesh.ply" \
    "$WS/mvs/scene_mesh.mvs" >> "$WS/mvs/reconstruct.log" 2>&1
else
  RECON_CUDA=()
  has_opt --cuda-device "$MVS/ReconstructMesh" && RECON_CUDA+=(--cuda-device "$CUDA_DEVICE")
  run_stage reconstruct "$WS/mvs/reconstruct.log" "$MVS/ReconstructMesh" -i "$WS/mvs/scene_dense.mvs" \
    -o "$WS/mvs/scene_mesh.ply" "${RECON_CUDA[@]}" --export-type ply \
    --remove-spurious 5 --remove-spikes 1 --close-holes "$CLOSE_HOLES" --smooth "$SMOOTH" \
    --free-space-support 1 --target-face-num 3000000 --min-point-distance 0.8
fi

TEXTURE_INPUT="$WS/mvs/scene_mesh.mvs"
if [ "$ENABLE_REFINE" = "1" ]; then
  # Photometric refinement is what recovers fine detail lost by meshing.
  # Previous settings (max-views 2, scales 1) disabled most of its effect.
  REFINE_CUDA=()
  if has_opt --cuda-device "$MVS/RefineMesh"; then
    REFINE_CUDA+=(--cuda-device "$REFINE_DEVICE")
    has_opt --cuda-finalize "$MVS/RefineMesh" && REFINE_CUDA+=(--cuda-finalize 1)
  fi
  if run_stage refine "$WS/mvs/refine.log" timeout --signal=TERM --kill-after=60s \
      "${REFINE_TIMEOUT_SECONDS}s" "$MVS/RefineMesh" -i "$WS/mvs/scene_mesh.mvs" \
      -o "$WS/mvs/scene_refined.ply" "${REFINE_CUDA[@]}" \
      --resolution-level 0 --max-views 6 --scales "$REFINE_SCALES" --decimate "$REFINE_DECIMATE" \
      --close-holes 0 --ensure-edge-size 1 --max-face-area 16 --reduce-memory 1 \
    && [ -s "$WS/mvs/scene_refined.mvs" ]; then
    TEXTURE_INPUT="$WS/mvs/scene_refined.mvs"
  else
    [ -n "$RESUME" ] || warn "RefineMesh failed or timed out; texturing the unrefined mesh"
  fi
else
  if [ "$RESUME" = "refine" ]; then RESUME=""; fi
  write_status "refine"
  printf '%s\n' "RefineMesh skipped (SF_ENABLE_REFINE=${ENABLE_REFINE}); using reconstructed mesh directly" \
    | tee -a "$WS/mvs/refine.log"
fi

# ---------- texture ----------
texture() {
  TEXTURE_CUDA=()
  has_opt --cuda-device "$MVS/TextureMesh" && TEXTURE_CUDA+=(--cuda-device "$TEXTURE_DEVICE")
  run_stage texture "$WS/mvs/texture.log" timeout --signal=TERM --kill-after=30s \
    "${TEXTURE_TIMEOUT_SECONDS}s" "$MVS/TextureMesh" -i "$TEXTURE_INPUT" \
    -o "$WS/mvs/mesh_unfiltered.glb" --export-type glb "${TEXTURE_CUDA[@]}" \
    --close-holes 0 --global-seam-leveling "$1" --local-seam-leveling "$2" \
    --outlier-threshold "$TEXTURE_OUTLIER" --empty-color 16744231
}
if ! texture "$GLOBAL_SEAM_LEVELING" "$LOCAL_SEAM_LEVELING"; then
  if [ "$GLOBAL_SEAM_LEVELING$LOCAL_SEAM_LEVELING" != "00" ]; then
    warn "texturing with seam leveling failed; retrying without it (visible seams likely)"
    texture 0 0
  else
    exit 1
  fi
fi

test -s "$WS/mvs/mesh_unfiltered.glb"
write_status postprocess
# The postprocess workers normally arrive via the runner; copy them from the
# shared install so manually created workspaces work the same way.
for worker in embed_texture.py filter_glb_components.py orient_glb.py mesh_repair.py; do
  [ -f "$WS/$worker" ] || cp "/root/spatialforge-rebuild/$worker" "$WS/$worker"
done
"$PY" "$WS/embed_texture.py" \
  "$WS/mvs/mesh_unfiltered.glb" "$WS/mvs/mesh_unfiltered.png"
LOCAL_COMPONENT="${SF_SINGLE_COMPONENT:-0}"
  COMPONENT_ARGS=()
  if [ "$LOCAL_COMPONENT" = "1" ]; then COMPONENT_ARGS+=(--largest-component); fi
  if [ "${SF_PRESERVE_COMPONENTS:-0}" = "1" ]; then COMPONENT_ARGS+=(--preserve-components); fi
"$PY" "$WS/filter_glb_components.py" \
    "$WS/mvs/mesh_unfiltered.glb" "$WS/mvs/mesh.glb" "$WS/component-report.json" "${COMPONENT_ARGS[@]}"
if [ "$MESH_REPAIR" = "1" ] && "$PY" -c 'import numpy, trimesh' >/dev/null 2>&1; then
  "$PY" "$WS/mesh_repair.py" \
    "$WS/mvs/mesh.glb" "$WS/mvs/mesh_repaired.glb" \
    --report "$WS/repair-report.json" \
    --max-hole-edges 30 --min-component-area-ratio "${SF_COMPONENT_MIN_AREA:-0.002}" \
    && mv "$WS/mvs/mesh_repaired.glb" "$WS/mvs/mesh.glb"
else
  warn "mesh repair skipped (no trimesh on the GPU host or SF_MESH_REPAIR=0)"
fi
"$PY" "$WS/orient_glb.py" "$WS/mvs/mesh.glb"
# Delivery LODs: the full mesh is often 50-200 MB with ~1M faces, which no
# browser or engine imports happily. Build a preview (what /worlds loads) and a
# low LOD from the same textured mesh; both keep the source texture.
if [ "${SF_BUILD_LODS:-1}" = "1" ] && "$PY" -c 'import trimesh, fast_simplification' >/dev/null 2>&1; then
  [ -f "$WS/build_lods.py" ] || cp "/root/spatialforge-rebuild/build_lods.py" "$WS/build_lods.py"
  "$PY" "$WS/build_lods.py" "$WS/mvs/mesh.glb" >> "$WS/mvs/lods.log" 2>&1 \
    || warn "LOD generation failed (see mvs/lods.log)"
else
  warn "LOD generation skipped (trimesh/fast_simplification unavailable or SF_BUILD_LODS=0)"
fi

if "$PY" -c 'import numpy, trimesh' >/dev/null 2>&1; then
  "$PY" "$WS/inspect_asset.py" \
    "$WS/mvs/mesh.glb" "$WS/quality-report.json"
else
  # Minimal A-server images intentionally keep the OpenMVS runtime lean. The
  # local queue runner downloads mesh.glb and performs this audit with its
  # development Python environment before reporting completion.
  warn "numpy/trimesh unavailable on GPU host; GLB audit deferred to local runner"
fi

"$PY" - "$WS" "$(($(date +%s)-started))" "$PROFILE" <<'PY'
import json, pathlib, sys
ws = pathlib.Path(sys.argv[1])
def load(name):
    try:
        return json.loads((ws / name).read_text())
    except Exception:
        return None
warnings = [w for w in (ws / "warnings.txt").read_text().splitlines() if w.strip()]
seva = load("seva/run.json")
if seva:
    warnings.append("模型来自 AI 生成视图；隐藏面形状和跨视角一致性仍需人工检查。")
    if float(seva.get("orbit_degrees") or 0) < 180:
        warnings.append("当前视角仅覆盖局部，未覆盖物体背面；本结果为局部重建候选。")
result = {
    "schemaVersion": 1, "qualityTier": "mvs-candidate", "qualityStatus": "needs_review",
    "model": "COLMAP+OpenMVS", "execution": "remote", "profile": sys.argv[3],
    "mesh": "mesh.glb", "inputImages": (load("sfm-report.json") or {}).get("inputImages"),
    "sfm": load("sfm-report.json"), "config": load("pipeline-config.json"),
    "warnings": warnings, "scaleCalibrated": False, "ueValidated": False,
    "collision": None, "lods": [], "status": "completed",
    "elapsedSeconds": int(sys.argv[2]),
    "componentReport": load("component-report.json"),
}
if seva:
    result.update(model="SEVA+COLMAP+OpenMVS", qualityTier="single-image-partial-candidate",
                  sourceViews="generated", coverage=seva.get("coverage"),
                  generationProfile=seva.get("profile"))
(ws / "result.json.tmp").write_text(json.dumps(result, ensure_ascii=False))
(ws / "result.json.tmp").replace(ws / "result.json")
PY
write_status completed completed "Asset generation completed"
