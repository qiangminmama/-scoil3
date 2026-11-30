#!/bin/bash
# Re-download the SEVA weights on host A after they were deleted to free disk.
# Resumable and idempotent: each file is skipped once its exact size matches.
# Progress: /opt/wm/seva-restore.log ; final marker: RESTORE_DONE or RESTORE_FAILED
#
# Direct huggingface.co is unreachable from A (DNS returns IPv6 only, no IPv6
# default route, IPv4 gives 000), so everything goes through hf-mirror.com,
# which answered 200. The SEVA repo is gated, hence the bearer token.
set -u
LOG=/opt/wm/seva-restore.log
exec >>"$LOG" 2>&1
echo "=== $(date '+%F %T') restore start"

T=$(cat /root/.cache/huggingface/token 2>/dev/null) || { echo "RESTORE_FAILED: no HF token"; exit 1; }
[ -n "$T" ] || { echo "RESTORE_FAILED: empty HF token"; exit 1; }
MIRROR=https://hf-mirror.com
W=/opt/wm/weights/seva
mkdir -p "$W/clip" "$W/sd21-vae/vae"

# fetch <dest> <expected-bytes> <url> [auth]
fetch() {
  local dest="$1" expect="$2" url="$3" auth="${4:-}"
  local have
  for attempt in 1 2 3 4 5 6 7 8; do
    have=$(stat -c %s "$dest" 2>/dev/null || echo 0)
    if [ "$have" = "$expect" ]; then
      echo "ok $(basename "$dest") ($expect bytes)"
      return 0
    fi
    echo "$(basename "$dest") attempt $attempt: have $have / $expect"
    if [ -n "$auth" ]; then
      curl -sSL -C - --retry 3 --speed-limit 50000 --speed-time 60 \
        -H "Authorization: Bearer $T" -o "$dest" "$url"
    else
      curl -sSL -C - --retry 3 --speed-limit 50000 --speed-time 60 -o "$dest" "$url"
    fi
    sleep 3
  done
  have=$(stat -c %s "$dest" 2>/dev/null || echo 0)
  [ "$have" = "$expect" ] || { echo "RESTORE_FAILED: $dest incomplete ($have/$expect)"; return 1; }
}

# 1. SEVA v1.1 UNet, gated repo
fetch "$W/modelv1.1.safetensors" 5056009640 \
  "$MIRROR/stabilityai/stable-virtual-camera/resolve/main/modelv1.1.safetensors" auth || exit 1

# 2. open_clip ViT-H-14 laion2b_s32b_b79k, used by seva/modules/conditioner.py
fetch "$W/clip/open_clip_model.safetensors" 3944517836 \
  "$MIRROR/laion/CLIP-ViT-H-14-laion2B-s32B-b79K/resolve/main/open_clip_pytorch_model.safetensors" || exit 1

# 3. SD 2.1-base VAE, used by seva/modules/autoencoder.py (subfolder="vae")
fetch "$W/sd21-vae/vae/diffusion_pytorch_model.safetensors" 334643276 \
  "$MIRROR/stabilityai/stable-diffusion-2-1-base/resolve/main/vae/diffusion_pytorch_model.safetensors" || exit 1
fetch "$W/sd21-vae/vae/config.json" 553 \
  "$MIRROR/stabilityai/stable-diffusion-2-1-base/resolve/main/vae/config.json" || exit 1

echo "--- final sizes ---"
find "$W" -type f -printf "%s  %p\n" | sort -rn
echo "disk: $(df -h / | tail -1)"
echo "RESTORE_DONE"
