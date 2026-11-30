#!/usr/bin/env bash
# Freeze the SfM result of the 76-image benchmark into a reusable fixture.
#
# Why: COLMAP feature extraction + exhaustive matching costs ~45 min on this host
# (apt COLMAP has no CUDA, so SF_COLMAP_GPU=0 and SIFT runs on 8 CPU cores), and
# it is upstream of every OpenMVS stage we are measuring. The baseline job
# 86bc00af never ran it either -- its timings start at `interface` because the
# runner inherited the sparse model from a parent job. Pay it once, keep it.
#
# After this, an A/B run starts at `interface` (~15 min) instead of ~70 min.
set -euo pipefail
SRC=${1:-/root/spatialforge-rebuild/jobs/gpu-ab-1}
FIX=/opt/mvs-cuda/fixture-76

[ -d "$SRC/undistorted/sparse" ] || { echo "FATAL: $SRC has no undistorted sparse model yet"; exit 1; }

mkdir -p "$FIX"
# undistorted/ is everything InterfaceCOLMAP needs: images plus the sparse model.
# Hard-link the images so the fixture costs no extra space on this 48 GB disk.
cp -al "$SRC/undistorted" "$FIX/undistorted" 2>/dev/null || cp -a "$SRC/undistorted" "$FIX/undistorted"
ln "$SRC/source.zip" "$FIX/source.zip" 2>/dev/null || cp "$SRC/source.zip" "$FIX/source.zip"
cp -f "$SRC/pipeline.sh" "$FIX/pipeline.sh"
cp -f "$SRC/sfm-report.json" "$FIX/sfm-report.json" 2>/dev/null || true

echo "== fixture at $FIX"
echo "  undistorted images: $(ls "$FIX/undistorted/images" 2>/dev/null | wc -l)"
echo "  sparse model:       $(ls "$FIX/undistorted/sparse" 2>/dev/null | tr '\n' ' ')"
du -sh "$FIX"
cat "$FIX/sfm-report.json" 2>/dev/null
df -h / | tail -1
