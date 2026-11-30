#!/usr/bin/env bash
# Reconstruct a completed generator job directly from its original images.
# Usage: bash reconstruct_generated_views.sh /path/to/job/views /path/to/new-output [mesh|splat|both]
set -euo pipefail
here=$(cd "$(dirname "$0")" && pwd)
views=$(realpath "${1:?directory containing rings.json and the generated images}")
out=${2:?new output directory}
# A separate directory keeps the existing preview and prior MVS job recoverable.
mkdir "$out"
out=$(realpath "$out")
python="${PYTHON:-python3}"
product="${3:-mesh}"
case "$product" in mesh|splat|both) ;; *) echo "Expected mesh, splat, or both" >&2; exit 2 ;; esac
"$python" "$here/calibrate_generated_views.py" --views "$views" --out "$out/calibration" \
  --expected-views "${EXPECTED_VIEWS:-126}"
model="$out/calibration/model"
if [ "$product" = mesh ] || [ "$product" = both ]; then
  bash "$here/openmvs_from_poses.sh" "$views" "$model" "$out/mvs" \
    2>&1 | tee "$out/openmvs.log"
  "$python" "$here/omvs_to_glb.py" --obj "$out/mvs/scene_textured.obj" --out "$out/mesh"
fi
if [ "$product" = splat ] || [ "$product" = both ]; then
  "$python" "$here/colmap_to_cameras.py" --model "$model" --out "$out/cameras"
  "$python" "$here/train_splat.py" --recon "$out/cameras/train" --views "$views" \
    --calibrated --holdout 8 --holdout-dir "$out/holdout" --out "$out/splat.ply" --out-json "$out/splat-metrics.json"
fi
