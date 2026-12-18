#!/usr/bin/env bash
# Single-image job: Stable Virtual Camera generates an orbit, then the normal
# COLMAP + OpenMVS pipeline reconstructs it.
set -euo pipefail

WS="$1"
cd "$WS"

SEVA_PY="${SF_SEVA_PYTHON:-/opt/wm/venv/bin/python}"
# /opt/sf/run_a.py is the long-running SEVA HTTP service; the one-shot CLI
# lives in the SEVA checkout and needs that directory as its working directory.
SEVA_HOME="${SF_SEVA_HOME:-/opt/wm/seva}"
SEVA_RUNNER="${SF_SEVA_RUNNER:-run_a.py}"
VIEWS="${SF_SEVA_VIEWS:-20}"
L_SHORT="${SF_SEVA_L_SHORT:-576}"
STEPS="${SF_SEVA_STEPS:-30}"
SEVA_ROOT="${SF_SEVA_ROOT:-/opt/wm/seva/runs}"
NAME="seva-$(date +%s)-$$"

echo "seva: views=$VIEWS short_side=$L_SHORT steps=$STEPS name=$NAME home=$SEVA_HOME"
if ! ( cd "$SEVA_HOME" && "$SEVA_PY" "$SEVA_RUNNER" \
  --image "$WS/input.png" --name "$NAME" \
  --num_targets "$VIEWS" --L_short "$L_SHORT" --num_steps "$STEPS" ) \
  > "$WS/seva.log" 2>&1; then
  tail -20 "$WS/seva.log" >&2 || true
  echo '{"stage":"failed","status":"failed","message":"SEVA generation failed"}' > "$WS/progress.json"
  exit 3
fi

FRAMES=""
for candidate in "$SEVA_ROOT/$NAME"/out/*/scene/samples-rgb; do
  if [ -d "$candidate" ]; then FRAMES="$candidate"; break; fi
done
if [ -z "$FRAMES" ] || [ ! -d "$FRAMES" ]; then
  echo "SEVA produced no frames (looked under $SEVA_ROOT/$NAME/out/*/scene/samples-rgb)" >&2
  exit 3
fi

COUNT=$(find "$FRAMES" -maxdepth 1 -name '*.png' | wc -l)
echo "seva frames: $COUNT"
if [ "$COUNT" -lt 8 ]; then
  echo "SEVA returned only $COUNT frames; need at least 8 for calibration" >&2
  exit 3
fi

mkdir -p "$WS/images" "$WS/seva"
find "$WS/images" -mindepth 1 -delete 2>/dev/null || true
cp "$FRAMES"/*.png "$WS/images/"
[ -f "$SEVA_ROOT/$NAME/run.json" ] && cp "$SEVA_ROOT/$NAME/run.json" "$WS/seva/run.json" || true

python3 - "$WS" <<'PY'
import json, pathlib, sys, zipfile

ws = pathlib.Path(sys.argv[1])
frames = sorted((ws / "images").glob("*.png"))
meta_path = ws / "seva" / "run.json"
meta = {}
if meta_path.is_file():
    try:
        meta = json.loads(meta_path.read_text())
    except ValueError:
        meta = {}
meta.update({"sourceViews": "generated", "frameCount": len(frames),
             "coverage": meta.get("orbit_degrees", 360)})
meta_path.write_text(json.dumps(meta, ensure_ascii=False))
with zipfile.ZipFile(ws / "source.zip", "w", zipfile.ZIP_STORED) as bundle:
    for path in frames:
        bundle.write(path, path.name)
print("source.zip frames", len(frames))
PY

exec "$WS/pipeline.sh" "$WS"
