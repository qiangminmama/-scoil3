#!/usr/bin/env bash
# Is the generated video an independent render, or just the PNG frames muxed?
# And what camera distribution did COLMAP actually recover from those frames?
set -uo pipefail

S=/opt/wm/seva/runs/lion24/out/img2trajvid_s-prob/scene
W=/root/spatialforge-rebuild/jobs/seva-lion24

echo "=== video and frames"
ls -la "$S/samples-rgb.mp4" 2>&1
echo "png frames: $(ls "$S"/samples-rgb/*.png 2>/dev/null | wc -l)"
echo "png bytes:  $(du -sb "$S/samples-rgb" 2>/dev/null | cut -f1)"
echo "first-pass frames: $(ls "$S"/first-pass/samples-rgb/*.png 2>/dev/null | wc -l)"

echo "=== decoders available"
for tool in ffprobe ffmpeg; do
  if command -v "$tool" > /dev/null 2>&1; then echo "$tool: $(command -v $tool)"; else echo "$tool: absent"; fi
done

echo "=== frame resolution"
/usr/bin/python3 - "$S/samples-rgb" <<'PY' 2>&1
import struct, sys
from pathlib import Path
for path in sorted(Path(sys.argv[1]).glob("*.png"))[:2]:
    head = path.read_bytes()[:33]
    width, height = struct.unpack(">II", head[16:24])
    print(f"{path.name}: {width}x{height}")
PY

echo "=== camera spread"
PY_BIN=/usr/bin/python3
if /opt/wm/venv/bin/python -c 'import numpy' > /dev/null 2>&1; then
  PY_BIN=/opt/wm/venv/bin/python     # system python3 has no numpy on this host
fi
echo "python: $PY_BIN"
for model in "$W/colmap/sparse_loose/0" "$W/colmap/sparse/0"; do
  if [ -f "$model/images.bin" ]; then
    echo "model: $model"
    "$PY_BIN" /root/camera_spread.py "$model" 2>&1
    break
  fi
done
echo DIAG_DONE
