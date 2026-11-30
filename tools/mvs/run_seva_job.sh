#!/usr/bin/env bash
set -euo pipefail
# Reconstruct SEVA exports with the same quality gates as the single-photo UI.

RUN=${1:?usage: run_seva_job.sh <seva-run-name> <job-name>}
JOB=${2:?usage: run_seva_job.sh <seva-run-name> <job-name>}

FRAMES="/opt/wm/seva/runs/$RUN/out/img2trajvid_s-prob/scene/samples-rgb"
BASE=/root/spatialforge-rebuild
WS="$BASE/jobs/$JOB"
BIN=${SF_MVS_DIR:-/opt/mvs-cuda/build/bin}
COLMAP_BIN=${SF_COLMAP:-/opt/colmap-cuda/bin/colmap}
TEMPLATE=${SF_PIPELINE:-$BASE/jobs/86bc00af296d45dea88d35119a15d47f/pipeline.sh}

[ -d "$FRAMES" ] || { echo "FATAL: no frames at $FRAMES"; exit 1; }
[ -x "$BIN/TextureMesh" ] || { echo "FATAL: no CUDA OpenMVS at $BIN"; exit 1; }
[ -x "$COLMAP_BIN" ] || { echo "FATAL: no CUDA COLMAP at $COLMAP_BIN"; exit 1; }
[ -f "$TEMPLATE" ] || { echo "FATAL: no pipeline template at $TEMPLATE"; exit 1; }

AVAIL_MB=$(df -m --output=avail / | tail -1 | tr -d ' ')
[ "$AVAIL_MB" -ge 2048 ] || { echo "FATAL: only ${AVAIL_MB}MB free on /; need 2GB"; exit 1; }
echo "free disk: ${AVAIL_MB}MB"

mkdir -p "$WS"
# The pipeline takes its input as source.zip. `zip` is not installed on this
# host, so build the archive with python.
/usr/bin/python3 - "$FRAMES" "$WS/source.zip" <<'PY'
import hashlib, sys, zipfile
from pathlib import Path
frames = sorted(Path(sys.argv[1]).glob("*.png"))
if not frames:
    raise SystemExit("no PNG frames found")
with zipfile.ZipFile(sys.argv[2], "w", zipfile.ZIP_DEFLATED) as bundle:
    for frame in frames:
        data = frame.read_bytes()
        bundle.writestr(hashlib.sha256(data).hexdigest() + ".png", data)
print(f"source.zip: {len(frames)} frames")
PY

cp -f "$TEMPLATE" "$WS/pipeline.sh"
for helper in embed_texture.py filter_glb_components.py orient_glb.py inspect_asset.py; do
  [ -f "$BASE/$helper" ] && cp -f "$BASE/$helper" "$WS/$helper"
done
chmod +x "$WS/pipeline.sh"

# SEVA views carry a narrow fixed-FoV camera trajectory. Keep the shared-camera
# and high-detail quality profile, but do not force half-resolution depth maps.
nohup setsid env \
  SF_PROFILE=quality SF_COLMAP="$COLMAP_BIN" SF_COLMAP_GPU=1 SF_PYTHON=/usr/bin/python3 \
  SF_MVS_DIR="$BIN" OMP_NUM_THREADS=8 MKL_NUM_THREADS=8 OPENBLAS_NUM_THREADS=8 \
  SF_SINGLE_CAMERA=1 SF_SIFT_MAX_SIZE=2048 \
  SF_UNDISTORT_MAX_SIZE=704 SF_DENSIFY_MAX_RESOLUTION=704 SF_DENSIFY_RESOLUTION_LEVEL=0 SF_SINGLE_COMPONENT=1 \
  flock -w 7200 "$BASE/gpu.lock" "$WS/pipeline.sh" "$WS" \
  > "$WS/launcher.log" 2>&1 < /dev/null &
sleep 3
echo "started; workspace $WS"
pgrep -af 'pipeline.sh' | head -3
