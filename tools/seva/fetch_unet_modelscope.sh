#!/bin/bash
# Fetch the SEVA v1.1 UNet from ModelScope instead of hf-mirror.
#
# Why: huggingface.co is unreachable from host A (IPv6-only DNS, no IPv6 route)
# and from the workstation (DNS poisoned to a Dropbox IP). hf-mirror.com serves
# non-gated repos at 10 MB/s but throttles the gated stable-virtual-camera repo
# to 13 KB/s per connection; 16 parallel ranges degraded to 19-40 KB/s total,
# an ETA of 33-71 hours. ModelScope carries the same file, byte-identical in
# size at 5,056,009,640, needs no token, and measured 13.5 MB/s.
#
# Resumable and idempotent. Progress: /opt/wm/seva-unet.log
# Final marker: UNET_DONE or UNET_FAILED
set -u
LOG=/opt/wm/seva-unet.log
exec >>"$LOG" 2>&1
echo "=== $(date '+%F %T') modelscope unet fetch start"

DEST=/opt/wm/weights/seva/modelv1.1.safetensors
EXPECT=5056009640
REPO="stabilityai/stable-virtual-camera"
URL="https://www.modelscope.cn/api/v1/models/${REPO}/repo?Revision=master&FilePath=modelv1.1.safetensors"

mkdir -p "$(dirname "$DEST")"

for attempt in $(seq 1 12); do
  have=$(stat -c %s "$DEST" 2>/dev/null || echo 0)
  if [ "$have" = "$EXPECT" ]; then
    echo "ok modelv1.1.safetensors ($EXPECT bytes)"
    break
  fi
  echo "attempt $attempt: $have / $EXPECT  $(date '+%T')"
  # -C - resumes; ModelScope honours Range (verified 206).
  curl -4 -sSL -C - --retry 5 --retry-delay 5 --retry-all-errors \
    --connect-timeout 20 --speed-limit 10240 --speed-time 120 \
    -o "$DEST" "$URL"
  sleep 2
done

have=$(stat -c %s "$DEST" 2>/dev/null || echo 0)
if [ "$have" != "$EXPECT" ]; then
  echo "UNET_FAILED: $have / $EXPECT"
  exit 1
fi

# A safetensors file starts with an 8-byte little-endian header length followed
# by that many bytes of JSON, so this catches a silently truncated or
# error-page download that happens to match on size.
python3 - "$DEST" <<'PY'
import json, struct, sys
p = sys.argv[1]
with open(p, "rb") as f:
    n = struct.unpack("<Q", f.read(8))[0]
    if not (0 < n < 100_000_000):
        print(f"UNET_FAILED: implausible safetensors header length {n}")
        sys.exit(1)
    meta = json.loads(f.read(n))
print(f"safetensors header ok: {len(meta)} tensor entries")
PY
rc=$?
[ "$rc" = 0 ] || { echo "UNET_FAILED: header check rc=$rc"; exit 1; }

echo "--- all SEVA weights ---"
find /opt/wm/weights/seva -type f -printf "%s  %p\n" | sort -rn
echo "disk: $(df -h / | tail -1)"
echo "UNET_DONE"
