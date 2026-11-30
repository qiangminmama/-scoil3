#!/bin/bash
# Two-hop SEVA turntable, using the same chunk strategy the web runner ships
# (`interp-gt`), so the numbers here match production.
#
# Usage: chain2.sh <name-prefix> <anchor.png> <arc-degrees> <num_targets> <hops> <camera_scale>
set -u
PREFIX="$1"; IMAGE="$2"; ARC="$3"; FRAMES="$4"; HOPS="$5"; CS="${6:-2.0}"
IMG="$IMAGE"
for i in $(seq 1 "$HOPS"); do
  n="$PREFIX-h$i"
  echo "=== hop $i from $IMG $(date -Is)"
  flock -w 21600 /root/spatialforge-rebuild/gpu.lock \
    /opt/wm/venv/bin/python /opt/wm/seva/run_a2.py \
      --image "$IMG" --name "$n" \
      --num_targets "$FRAMES" --orbit_degrees "$ARC" \
      --L_short 576 --camera_scale "$CS" --chunk_strategy interp-gt \
      > "/opt/wm/seva/$n.log" 2>&1
  echo "=== hop $i exit=$? $(date -Is)"
  IMG=$(ls -1 /opt/wm/seva/runs/"$n"/out/img2trajvid_s-prob/scene/samples-rgb/*.png 2>/dev/null | sort | tail -1)
  if [ -z "$IMG" ]; then echo "hop $i produced no frames, aborting"; exit 1; fi
  cp "$IMG" "/opt/wm/seva/chain-$n-last.png"
  IMG="/opt/wm/seva/chain-$n-last.png"
done
echo "CHAIN_DONE"
