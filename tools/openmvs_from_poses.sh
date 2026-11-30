#!/usr/bin/env bash
# Generated PINHOLE views and their text model -> full-resolution OpenMVS OBJ.
# Same arguments as the worker invoked by gen128.sh.
set -euo pipefail
views=$(realpath "${1:?views directory}")
model=$(realpath "${2:?COLMAP model directory}")
mkdir -p "${3:?output directory}"
out=$(realpath "$3")
bin="${OPENMVS_BIN:-/usr/local/bin}"
colmap="${COLMAP_BIN:-colmap}"
cd "$out"
# Leave previous outputs intact. Fresh work also prevents OpenMVS from silently
# reusing depth maps computed for a different pose set.
stage=$(mktemp -d "$out/.reconstruction.XXXXXXXX")
cd "$stage"
mkdir -p dense/sparse
ln -s "$views" dense/images
# The generator writes undistorted PINHOLE images. Passing the originals here
# avoids a second rasterisation and preserves pixel coordinates used in the poses.
awk '!/^#/ && NF {if ($2 != "PINHOLE") exit 1; n++} END {if (!n) exit 1}' "$model/cameras.txt"
"$colmap" model_converter --input_path "$model" --output_path dense/sparse --output_type BIN
"$bin/InterfaceCOLMAP" -i "$stage/dense" -o scene.mvs --image-folder "$views"
device="${SF_MVS_CUDA_DEVICE:-auto}"
run_mvs() {
  local tool="$1"
  shift
  local executable="$bin/$tool"
  local help
  help=$("$executable" --help 2>&1 || true)
  if [[ "$help" == *--cuda-device* ]]; then
    "$executable" "$@" --cuda-device "${device/auto/0}"
  elif [[ "$device" == auto || "$device" == -2 ]]; then
    "$executable" "$@"
  else
    echo "$tool does not support --cuda-device on this build" >&2
    return 2
  fi
}
# OpenMVS's interface archive can retain the sparse cloud in .mvs and
# export dense points separately. Use the native archive for the mesher.
run_mvs DensifyPointCloud -i scene.mvs -o scene_dense.mvs --archive-type 2 \
  --resolution-level 0 --number-views-fuse "${SF_FUSE_VIEWS:-3}"
"$bin/ReconstructMesh" -i scene_dense.mvs -o scene_mesh.mvs --archive-type 2 --close-holes 0 --smooth 0
run_mvs RefineMesh -i scene_mesh.mvs -o scene_refined.mvs --archive-type 2 --resolution-level 0 --decimate 1 --close-holes 0
run_mvs TextureMesh -i scene_refined.mvs -o scene_textured.mvs --export-type obj --resolution-level 0 \
  --decimate 1 --close-holes 0 --global-seam-leveling "${SF_GLOBAL_SEAM_LEVELING:-1}" \
  --local-seam-leveling "${SF_LOCAL_SEAM_LEVELING:-1}"
test -s scene_textured.obj
# The caller expects out/scene_textured.obj. Keep its sidecars in the same
# directory and expose the OBJ only after the companion files are in place.
for file in scene_textured*; do
  case "$file" in *.obj|*.mvs) continue ;; esac
  ln -sfn "$stage/$file" "$out/$file"
done
ln -sfn "$stage/scene_textured.obj" "$out/scene_textured.obj"
echo "OPENMVS_POSES_DONE $stage"
