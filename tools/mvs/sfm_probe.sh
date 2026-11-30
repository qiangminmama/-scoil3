#!/usr/bin/env bash
# Can COLMAP recover camera poses from a set of synthetic multi-view frames?
# This is the gate for the whole pipeline: without registered cameras there is
# nothing for OpenMVS to densify. Runs SfM only (seconds to minutes), so a bad
# frame set is rejected before committing to a full reconstruction.
#
# Usage: sfm_probe.sh <source.zip|image-dir> <workspace>
set -euo pipefail

SRC=${1:?usage: sfm_probe.sh <source.zip|image-dir> <workspace>}
W=${2:?usage: sfm_probe.sh <source.zip|image-dir> <workspace>}
COLMAP=${SF_COLMAP:-/opt/colmap-cuda/bin/colmap}
MAX_SIZE=${SF_SIFT_MAX_SIZE:-1600}

[ -x "$COLMAP" ] || { echo "FATAL: no colmap at $COLMAP"; exit 1; }

rm -rf "$W"
mkdir -p "$W/images" "$W/sparse"
cd "$W"
if [ -d "$SRC" ]; then
  cp "$SRC"/*.png "$SRC"/*.jpg images/ 2>/dev/null || true
elif [ -f "$SRC" ]; then
  unzip -q -o "$SRC" -d images
else
  echo "FATAL: no source at $SRC"; exit 1
fi
COUNT=$(find images -type f | wc -l)
echo "images: $COUNT"
[ "$COUNT" -ge 3 ] || { echo "FATAL: need at least 3 images"; exit 1; }

echo "=== feature_extractor"
/usr/bin/time -f 'features %e s' "$COLMAP" feature_extractor \
  --database_path db.db --image_path images \
  --ImageReader.single_camera 1 \
  --SiftExtraction.use_gpu 1 \
  --SiftExtraction.max_image_size "$MAX_SIZE" > fe.log 2>&1 || { tail -20 fe.log; exit 1; }
grep -a 'features' fe.log | tail -1 || true
tail -2 fe.log

echo "=== exhaustive_matcher"
/usr/bin/time -f 'matching %e s' "$COLMAP" exhaustive_matcher \
  --database_path db.db --SiftMatching.use_gpu 1 > fm.log 2>&1 || { tail -20 fm.log; exit 1; }
tail -2 fm.log

echo "=== mapper"
/usr/bin/time -f 'mapper %e s' "$COLMAP" mapper \
  --database_path db.db --image_path images --output_path sparse > map.log 2>&1 || { tail -30 map.log; exit 1; }

echo "=== models"
ls sparse || true
BEST=""
BEST_N=0
for m in sparse/*/; do
  [ -d "$m" ] || continue
  echo "--- $m"
  "$COLMAP" model_analyzer --path "$m" 2>&1 | tail -10
  n=$("$COLMAP" model_analyzer --path "$m" 2>&1 | grep -ao 'Registered images: *[0-9]*' | grep -ao '[0-9]*$' || echo 0)
  if [ "${n:-0}" -gt "$BEST_N" ]; then BEST_N=$n; BEST=$m; fi
done
echo "=== verdict"
echo "registered_best: $BEST_N / $COUNT  (model $BEST)"
echo "=== disk"
df -h / | tail -1
echo SFM_PROBE_DONE
