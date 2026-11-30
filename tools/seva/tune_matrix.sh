#!/bin/bash
# Sequential SEVA tuning runs on host A.
# Each line of the matrix file:  <run-name>|<input-image>|<extra run_a.py args>
# One run at a time under the shared GPU lock, so they interleave safely with other queues.
# A run whose run.json already exists is skipped, so the same matrix can be relaunched.
set -u
MATRIX="${1:-/opt/wm/seva/tune-matrix-1.txt}"
while IFS='|' read -r name image args; do
  name="${name%$'\r'}"; image="${image%$'\r'}"; args="${args%$'\r'}"
  [ -z "${name:-}" ] && continue
  case "$name" in \#*) continue;; esac
  if [ -f "/opt/wm/seva/runs/$name/run.json" ]; then echo "=== skip $name (already done)"; continue; fi
  echo "=== start $name $(date -Is) :: $image $args"
  # shellcheck disable=SC2086
  flock -w 21600 /root/spatialforge-rebuild/gpu.lock \
    /opt/wm/venv/bin/python /opt/wm/seva/run_a.py \
      --image "$image" --name "$name" $args \
      > "/opt/wm/seva/$name.log" 2>&1
  echo "=== done $name exit=$? $(date -Is)"
done < "$MATRIX"
echo "TUNE_DONE"
