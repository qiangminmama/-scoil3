#!/usr/bin/env bash
# Run the production pipeline on the 76-image baseline input using the isolated
# CUDA build, so the only thing that changed versus job 86bc00af is the binaries.
# Baseline for comparison: densify 61s, reconstruct 462s, refine 408s, texture 343s,
# final mesh 1,022,867 vertices / 2,021,161 faces.
set -euo pipefail

BASE=/root/spatialforge-rebuild/jobs/86bc00af296d45dea88d35119a15d47f
WS=/root/spatialforge-rebuild/jobs/gpu-ab-1
BIN=/opt/mvs-cuda/build/bin

[ -x "$BIN/TextureMesh" ] || { echo "FATAL: no CUDA build at $BIN"; exit 1; }
[ -f "$BASE/source.zip" ] || { echo "FATAL: baseline source.zip is gone; upload it first"; exit 1; }

mkdir -p "$WS"
# Hard-link rather than copy: same filesystem, and the pipeline only reads it,
# so this saves 144 MB on a disk that has ~5 GB free.
[ -f "$WS/source.zip" ] || ln "$BASE/source.zip" "$WS/source.zip"
# Use the baseline job's own pipeline.sh. The copy at
# /root/spatialforge-rebuild/pipeline.sh is stale (18479 bytes, references
# $COLMAP before the toolchain block and dies under `set -u`), and using a
# different script than the baseline would invalidate the comparison.
cp -f "$BASE/pipeline.sh" "$WS/pipeline.sh"
for f in embed_texture.py filter_glb_components.py orient_glb.py inspect_asset.py; do
  [ -f "/root/spatialforge-rebuild/$f" ] && cp -f "/root/spatialforge-rebuild/$f" "$WS/$f"
done
chmod +x "$WS/pipeline.sh"
echo "pipeline.sh: $(stat -c %s "$WS/pipeline.sh") bytes, md5 $(md5sum "$WS/pipeline.sh" | cut -c1-12)"

# Same quality settings the runner uses for a 76-image job: render_budget()
# caps undistort/densify at 2048 and forces depth level 1. What differs:
#   SF_COLMAP     CUDA COLMAP 3.11.1 instead of apt 3.7 (no CUDA)
#   SF_COLMAP_GPU 1: SIFT extraction and matching on the 3080
#   SF_MVS_DIR    the sm_86 OpenMVS build with GPU texture statistics
#   OMP_NUM_THREADS 8 = nproc; the pipeline default of 10 oversubscribed 8 cores
COLMAP_BIN=${COLMAP_BIN:-/opt/colmap-cuda/bin/colmap}
nohup setsid env \
  SF_PROFILE=quality SF_COLMAP="$COLMAP_BIN" SF_COLMAP_GPU=1 SF_PYTHON=/usr/bin/python3 \
  SF_MVS_DIR="$BIN" OMP_NUM_THREADS=8 MKL_NUM_THREADS=8 OPENBLAS_NUM_THREADS=8 \
  SF_UNDISTORT_MAX_SIZE=2048 SF_DENSIFY_MAX_RESOLUTION=2048 SF_DENSIFY_RESOLUTION_LEVEL=1 \
  flock -w 7200 /root/spatialforge-rebuild/gpu.lock "$WS/pipeline.sh" "$WS" \
  > "$WS/launcher.log" 2>&1 < /dev/null &
sleep 3
echo "started; workspace $WS"
pgrep -af 'pipeline.sh' | head -3
