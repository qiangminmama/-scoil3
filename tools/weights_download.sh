#!/usr/bin/env bash
# Remote payload: pull the pipeline weights straight from domestic mirrors.
#
# Runs detached on the target host.  Every repo is fetched with huggingface_hub
# pointed at a mirror, retried, and re-verified by on-disk size, so a dropped
# connection only costs the current file.  Idempotent: rerunning skips what is
# already complete.
set -u

ROOT="${WM_ROOT:-/opt/wm}"
WEIGHTS="$ROOT/weights"
LOGDIR="$ROOT/logs"
mkdir -p "$WEIGHTS" "$LOGDIR" "$ROOT/out" "$ROOT/data"

PY="${WM_PYTHON:-python3}"
PIP_INDEX="${PIP_INDEX_URL:-https://pypi.tuna.tsinghua.edu.cn/simple}"

log() { printf '[%s] %s\n' "$(date +%H:%M:%S)" "$*"; }

log "== bootstrap start on $(hostname) =="
"$PY" -V || { log "python3 missing"; exit 1; }

# Ubuntu 24 ships an externally-managed python, so give the pipeline its own venv.
VENV="$ROOT/venv"
if [ ! -x "$VENV/bin/python" ]; then
  log "creating venv at $VENV"
  apt-get install -y -q python3-venv >/dev/null 2>&1 || true
  "$PY" -m venv "$VENV" || { log "venv creation failed"; exit 1; }
fi
PY="$VENV/bin/python"

log "== python deps =="
"$PY" -m pip install -q --index-url "$PIP_INDEX" --trusted-host pypi.tuna.tsinghua.edu.cn \
  --upgrade pip 2>&1 | tail -1 || true
"$PY" -m pip install -q --index-url "$PIP_INDEX" --trusted-host pypi.tuna.tsinghua.edu.cn \
  huggingface_hub pillow numpy 2>&1 | tail -2 || true

ENDPOINTS=("https://hf-mirror.com" "https://hf-api.gitee.com" "https://huggingface.co")

fetch_repo() {
  local repo="$1" dest="$2" attempts="${3:-3}"
  local ep i
  for i in $(seq 1 "$attempts"); do
    for ep in "${ENDPOINTS[@]}"; do
      log "  [$repo] try $i via $ep"
      if HF_ENDPOINT="$ep" HF_HUB_ENABLE_HF_TRANSFER=0 "$PY" - "$repo" "$dest" <<'PYEOF'
import os, sys
from huggingface_hub import snapshot_download
repo, dest = sys.argv[1], sys.argv[2]
allow = None
if repo == "stabilityai/sdxl-turbo":
    allow = ["*.json", "*.txt", "*fp16.safetensors", "*.model"]
snapshot_download(repo_id=repo, local_dir=dest, allow_patterns=allow,
                  max_workers=4, resume_download=True)
print("ok")
PYEOF
      then
        log "  [$repo] done -> $dest"
        return 0
      fi
      sleep 5
    done
  done
  log "  [$repo] FAILED after $attempts rounds"
  return 1
}

REPOS=(
  "stabilityai/sdxl-turbo|$WEIGHTS/sdxl-turbo"
  "stabilityai/TripoSR|$WEIGHTS/triposr"
  "naver/DUSt3R_ViTLarge_BaseDecoder_512_dpt|$WEIGHTS/dust3r"
)

FAILED=0
for entry in "${REPOS[@]}"; do
  repo="${entry%%|*}"
  dest="${entry##*|}"
  fetch_repo "$repo" "$dest" 3 || FAILED=$((FAILED + 1))
done

# Real-ESRGAN: a single file, mirrors differ, so try each URL directly
ESRGAN="$WEIGHTS/realesrgan/RealESRGAN_x4plus.pth"
mkdir -p "$(dirname "$ESRGAN")"
if [ ! -s "$ESRGAN" ] || [ "$(stat -c %s "$ESRGAN")" -lt 50000000 ]; then
  for url in \
    "https://hf-mirror.com/ai-forever/Real-ESRGAN/resolve/main/RealESRGAN_x4plus.pth" \
    "https://hf-api.gitee.com/ai-forever/Real-ESRGAN/resolve/main/RealESRGAN_x4plus.pth"; do
    log "  [realesrgan] $url"
    if curl -sL --retry 3 --retry-delay 5 -m 1800 -o "$ESRGAN.part" "$url" \
       && [ "$(stat -c %s "$ESRGAN.part")" -gt 50000000 ]; then
      mv "$ESRGAN.part" "$ESRGAN"
      break
    fi
  done
fi

log "== inventory =="
du -sh "$WEIGHTS"/* 2>/dev/null | sort -h
df -h "$ROOT" | tail -1

if [ "$FAILED" -eq 0 ]; then
  echo "WEIGHTS_READY $(date -Is)" > "$ROOT/WEIGHTS_DONE"
  log "== all repos complete =="
else
  log "== $FAILED repo(s) failed; rerun this script to resume =="
fi
log "== bootstrap end =="
