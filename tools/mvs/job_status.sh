#!/usr/bin/env bash
# One-shot status of a pipeline workspace: whether it still runs, which stages
# finished, and the tail of its log. Writes plain ASCII so it survives transport
# through terminals with a different code page.
#
# Usage: job_status.sh <job-name>
set -uo pipefail

JOB=${1:?usage: job_status.sh <job-name>}
WS=/root/spatialforge-rebuild/jobs/$JOB

echo "job: $JOB"
if pgrep -f "pipeline.sh $WS" > /dev/null; then
  echo "state: RUNNING"
else
  echo "state: NOT_RUNNING"
fi

LOG=$(ls -t "$WS"/*.log 2>/dev/null | head -1)
echo "log: ${LOG:-none}"
if [ -n "${LOG:-}" ]; then
  echo "--- stage markers"
  grep -aoE '\[(stage|STAGE)\][^|]*|^(features|matching|mapping|undistort|interface|densify|reconstruct|refine|texture|postprocess)[: ].*' "$LOG" \
    | tr -d '\000' | tail -20
  echo "--- tail"
  tail -c 1500 "$LOG" | tr -d '\000' | tr -cd '\11\12\15\40-\176' | tail -12
fi

echo "--- artifacts"
for f in scene.mvs scene_dense.mvs scene_mesh.mvs scene_refine.mvs scene_textured.mvs mesh.glb timings.jsonl manifest.json; do
  if [ -f "$WS/$f" ]; then
    printf '%s %s bytes\n' "$f" "$(stat -c %s "$WS/$f")"
  fi
done
find "$WS" -maxdepth 2 -name 'mesh.glb' -printf '%p %s bytes\n' 2>/dev/null
echo "--- disk"
df -h / | tail -1
echo JOB_STATUS_DONE
