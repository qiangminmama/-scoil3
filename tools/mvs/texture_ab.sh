#!/usr/bin/env bash
# Decisive stage-level A/B for the TextureMesh change.
#
# Both runs take the identical scene_refined.mvs and the identical command line
# the production pipeline uses; the only difference is the binary:
#   prod = /usr/local/bin/TextureMesh          (no texture CUDA kernels at all)
#   cuda = /opt/mvs-cuda/build/bin/TextureMesh (GPU face-map reduction, sm_86)
#
# TextureMesh does not move geometry, so vertices/faces must come out identical;
# what we are checking is that view selection and the atlas do not change.
# Runs detached. Markers: TEXTURE_AB_DONE / TEXTURE_AB_FAILED in the log.
set -uo pipefail

WS=${1:-/root/spatialforge-rebuild/jobs/gpu-ab-1}
OUT=/opt/mvs-cuda/ab
LOG=$OUT/texture_ab.log
IN=$WS/mvs/scene_refined.mvs
[ -s "$IN" ] || IN=$WS/mvs/scene_mesh.mvs

mkdir -p "$OUT"
exec >>"$LOG" 2>&1
echo "=== $(date '+%F %T') texture A/B start, input $IN"
[ -s "$IN" ] || { echo "TEXTURE_AB_FAILED: no textured-mesh input in $WS/mvs"; exit 1; }
ls -la "$IN"

run_one() {
  local tag="$1" bin="$2"
  local glb="$OUT/mesh_$tag.glb"
  echo "---- $tag : $bin"
  "$bin" --help >/dev/null 2>&1 || { echo "TEXTURE_AB_FAILED: $bin unusable"; return 1; }
  local t0 t1
  t0=$(date +%s)
  timeout 2400 "$bin" -i "$IN" -o "$glb" --export-type glb --cuda-device 0 \
    --close-holes 0 --global-seam-leveling 1 --local-seam-leveling 1 \
    --outlier-threshold 0.06 --empty-color 16744231 > "$OUT/texture_$tag.log" 2>&1
  local code=$?
  t1=$(date +%s)
  echo "  exit=$code wall=$((t1-t0))s out=$(stat -c %s "$glb" 2>/dev/null || echo 0) bytes"
  tr '\r' '\n' < "$OUT/texture_$tag.log" \
    | grep -oE '(Assigning the best view[^(]*|Generating texture atlas[^(]*|Mesh texturing completed[^(]*)\([^)]*\)' \
    | sed 's/^/    /'
  grep -c 'CUDA face-map reduction failed' "$OUT/texture_$tag.log" 2>/dev/null \
    | sed 's/^/    gpu-fallbacks: /'
  return $code
}

run_one prod /usr/local/bin/TextureMesh
run_one cuda /opt/mvs-cuda/build/bin/TextureMesh

echo "---- outputs"
ls -la "$OUT"/mesh_*.glb
echo "TEXTURE_AB_DONE"
df -h / | tail -1
