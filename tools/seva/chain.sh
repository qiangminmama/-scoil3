#!/bin/bash
# Chain several short SEVA orbits, re-anchoring each hop on the last frame of the
# previous one. A single 60-degree arc starts ghosting past ~40 degrees of yaw,
# so the only way to reach the side/back is to keep every hop inside the range
# the model can actually infer.
#
# Usage: chain.sh <name-prefix> <anchor.png> <arc-degrees> <num_targets> <hops>
set -u
PREFIX="$1"; IMAGE="$2"; ARC="$3"; FRAMES="$4"; HOPS="$5"
IMG="$IMAGE"
for i in $(seq 1 "$HOPS"); do
  n="$PREFIX-h$i"
  echo "=== hop $i from $IMG $(date -Is)"
  flock -w 21600 /root/spatialforge-rebuild/gpu.lock \
    /opt/wm/venv/bin/python /opt/wm/seva/run_a.py \
      --image "$IMG" --name "$n" \
      --num_targets "$FRAMES" --orbit_degrees "$ARC" \
      --L_short 576 --camera_scale 1.0 \
      > "/opt/wm/seva/$n.log" 2>&1
  echo "=== hop $i exit=$? $(date -Is)"
  IMG=$(ls -1 /opt/wm/seva/runs/"$n"/out/img2trajvid_s-prob/scene/samples-rgb/*.png 2>/dev/null | sort | tail -1)
  if [ -z "$IMG" ]; then echo "hop $i produced no frames, aborting"; exit 1; fi
  cp "$IMG" "/opt/wm/seva/chain-$n-last.png"
  IMG="/opt/wm/seva/chain-$n-last.png"
done
echo "CHAIN_DONE"
