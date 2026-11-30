#!/bin/bash
# Detached SEVA setup on host A. Safe to re-run: every step is resumable/idempotent.
# Progress: /opt/wm/seva-setup.log ; final marker line: SEVA_SETUP_DONE or SEVA_SETUP_FAILED
set -u
LOG=/opt/wm/seva-setup.log
exec >>"$LOG" 2>&1
echo "=== $(date '+%F %T') setup start"
fail() { echo "SEVA_SETUP_FAILED: $*"; exit 1; }

T=$(cat /root/.cache/huggingface/token 2>/dev/null) || fail "no HF token"
MIRROR=https://hf-mirror.com
W=/opt/wm/weights/seva
SRC=/opt/wm/src/stable-virtual-camera
mkdir -p "$W" /opt/wm/src

# 1. source code (tarball; git over this link is unreliable)
if [ ! -f "$SRC/pyproject.toml" ]; then
  rm -rf "$SRC" "$SRC.partial"; mkdir -p "$SRC.partial"
  # Direct GitHub is ~50 KB/s from A; the ghfast.top proxy answers in seconds.
  got=0
  for url in \
    https://ghfast.top/https://github.com/Stability-AI/stable-virtual-camera/archive/refs/heads/main.tar.gz \
    https://codeload.github.com/Stability-AI/stable-virtual-camera/tar.gz/refs/heads/main; do
    rm -f /tmp/seva.tar.gz
    echo "source from $url"
    if curl -sSL --retry 3 --speed-limit 20000 --speed-time 30 -o /tmp/seva.tar.gz "$url" \
       && tar -tzf /tmp/seva.tar.gz >/dev/null 2>&1; then
      got=1; break
    fi
  done
  [ "$got" = 1 ] || fail "source download"
  echo "source tarball: $(stat -c %s /tmp/seva.tar.gz) bytes"
  tar -xzf /tmp/seva.tar.gz -C "$SRC.partial" --strip-components=1 || fail "source extract"
  mv "$SRC.partial" "$SRC"
fi
echo "source ok: $(ls "$SRC" | tr '\n' ' ')"

# 2. SEVA v1.1 weights (5.06 GB), resumable
F="$W/modelv1.1.safetensors"
EXPECT=5056009640
for attempt in 1 2 3 4 5 6 7 8; do
  [ "$(stat -c %s "$F" 2>/dev/null || echo 0)" = "$EXPECT" ] && break
  echo "weights attempt $attempt, have $(stat -c %s "$F" 2>/dev/null || echo 0) bytes"
  curl -sSL -C - --retry 3 --speed-limit 50000 --speed-time 60 \
    -H "Authorization: Bearer $T" -o "$F" \
    "$MIRROR/stabilityai/stable-virtual-camera/resolve/main/modelv1.1.safetensors"
  sleep 3
done
[ "$(stat -c %s "$F" 2>/dev/null || echo 0)" = "$EXPECT" ] || fail "weights incomplete"
echo "weights ok: $(stat -c %s "$F") bytes"

echo "disk: $(df -h / | tail -1)"
echo "SEVA_WEIGHTS_DONE"
