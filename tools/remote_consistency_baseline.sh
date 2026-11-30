#!/usr/bin/env bash
# Run ON GPU box A once its SSH service accepts connections. Measures consistency of
# views that already exist, so we have a baseline before changing the generator.
# Nothing here generates or deletes data.
#
#   bash remote_consistency_baseline.sh /opt/wm/data/real128/images
#
# This script is host-agnostic. The only authorized target is A
# (ip.fz8.suanlix.cn:17348); do not run on B. The coarse gate is run in --calibrate
# mode on purpose: it reports distributions
# and does not claim a verdict, because NCC / inlier ratio do not measure
# geometric consistency (see docs/consistency-gate-calibration.md).
# If a directory has poses.json plus per-view *.npy depth, the reprojection gate
# runs too, and that one is the real decision.
set -u
. /opt/wm/venv/bin/activate

echo "== disk =="
df -h / | tail -1

echo "== opencv =="
python -c "import cv2; print('cv2', cv2.__version__)" 2>/dev/null || pip install -q opencv-python-headless

COARSE=/root/pipeline/consistency_gate.py
REPRO=/root/pipeline/reprojection_check.py
[ -f "$COARSE" ] || { echo "missing $COARSE: upload tools/consistency_gate.py first"; exit 1; }

for dir in "$@"; do
  name=$(basename "$(dirname "$dir")")_$(basename "$dir")
  echo "== coarse gate: $dir =="
  if [ -f "$dir/rings.json" ]; then order=rings.json; else order=sorted; fi
  python "$COARSE" --views "$dir" --order "$order" --calibrate \
    --out "/root/coarse_${name}.json"
  echo "rc=$?"

  if [ -f "$dir/poses.json" ] && [ -f "$REPRO" ]; then
    echo "== reprojection gate: $dir =="
    python "$REPRO" --views "$dir" --out "/root/reprojection_${name}.json"
    echo "rc=$?  (0=pass 2=warn/fail; this is the decision)"
  else
    echo "== reprojection gate skipped: no poses.json or no $REPRO =="
    echo "   depth per view is required; list /opt/wm/weights for a depth model first"
  fi
done
echo "BASELINE_DONE"
