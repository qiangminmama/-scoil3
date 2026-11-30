#!/bin/bash
# Run a list of SEVA experiments sequentially on the GPU host.
# Each line of the matrix file is:  <run-name>|<extra run_a.py args>
set -u
MATRIX="$1"
IMAGE="${IMAGE:-/opt/wm/seva/anchor-woman.png}"
while IFS='|' read -r name args; do
  [ -z "${name:-}" ] && continue
  case "$name" in \#*) continue;; esac
  echo "=== start $name $(date -Is) :: $args"
  # shellcheck disable=SC2086
  flock -w 7200 /root/spatialforge-rebuild/gpu.lock \
    /opt/wm/venv/bin/python /opt/wm/seva/run_a.py \
      --image "$IMAGE" --name "$name" $args \
      > "/opt/wm/seva/$name.log" 2>&1
  echo "=== done $name exit=$? $(date -Is)"
done < "$MATRIX"
echo "MATRIX_DONE"
