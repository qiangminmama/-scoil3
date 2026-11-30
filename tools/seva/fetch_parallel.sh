#!/bin/bash
# Parallel chunked re-download of the SEVA weights on host A.
#
# Why chunked: hf-mirror.com throttles the *gated* stable-virtual-camera repo to
# ~13 KB/s per connection (measured), while non-gated repos run at 10 MB/s. The
# throttle is per-connection, so 8 parallel ranges measured 475 KB/s aggregate,
# a 37x speedup. Range requests return 206, so chunking is safe.
#
# Direct huggingface.co is unreachable from A (IPv6-only DNS, no IPv6 route) and
# also blocked from the workstation, so the mirror is the only path.
#
# The token is passed via a 0600 curl config file, never on the command line,
# so it does not show up in `ps`.
#
# Resumable and idempotent: completed parts and completed files are skipped.
# Progress: /opt/wm/seva-fetch.log ; final marker: FETCH_DONE or FETCH_FAILED
set -u
LOG=/opt/wm/seva-fetch.log
exec >>"$LOG" 2>&1
echo "=== $(date '+%F %T') parallel fetch start"

W=/opt/wm/weights/seva
PARTS=$W/.parts
CFG=/tmp/.hfcfg
MIRROR=https://hf-mirror.com
CONNS=16

mkdir -p "$W/clip" "$W/sd21-vae/vae" "$PARTS"

TOKEN=$(cat /root/.cache/huggingface/token 2>/dev/null) || { echo "FETCH_FAILED: no token"; exit 1; }
[ -n "$TOKEN" ] || { echo "FETCH_FAILED: empty token"; exit 1; }
umask 077
printf 'header = "Authorization: Bearer %s"\n' "$TOKEN" > "$CFG"
chmod 600 "$CFG"
trap 'rm -f "$CFG"' EXIT
unset TOKEN

# ---- simple single-connection fetch, for the fast non-gated files ----
# fetch_simple <dest> <expected-bytes> <url>
fetch_simple() {
  local dest="$1" expect="$2" url="$3" have
  for attempt in $(seq 1 10); do
    have=$(stat -c %s "$dest" 2>/dev/null || echo 0)
    [ "$have" = "$expect" ] && { echo "ok $(basename "$dest") ($expect)"; return 0; }
    echo "$(basename "$dest") attempt $attempt: $have / $expect"
    curl -4 -sSL -C - --retry 5 --retry-delay 5 --retry-all-errors \
      --connect-timeout 20 -o "$dest" "$url"
    sleep 2
  done
  have=$(stat -c %s "$dest" 2>/dev/null || echo 0)
  [ "$have" = "$expect" ] || { echo "FETCH_FAILED: $dest ($have/$expect)"; return 1; }
}

# ---- parallel chunked fetch, for the throttled gated file ----
# fetch_chunked <dest> <expected-bytes> <url>
fetch_chunked() {
  local dest="$1" total="$2" url="$3"
  local have chunk lo hi i sz want done_all tot

  have=$(stat -c %s "$dest" 2>/dev/null || echo 0)
  [ "$have" = "$total" ] && { echo "ok $(basename "$dest") already complete"; return 0; }

  chunk=$(( (total + CONNS - 1) / CONNS ))
  echo "chunked: $total bytes into $CONNS parts of $chunk"

  # Retry rounds: each round launches one curl per incomplete part.
  local prev_tot=0 stall=0
  for round in $(seq 1 200); do
    done_all=1
    for i in $(seq 0 $((CONNS - 1))); do
      lo=$((i * chunk))
      hi=$((lo + chunk - 1))
      [ "$hi" -ge "$total" ] && hi=$((total - 1))
      want=$((hi - lo + 1))
      sz=$(stat -c %s "$PARTS/p$i" 2>/dev/null || echo 0)
      if [ "$sz" -lt "$want" ]; then
        done_all=0
        # -L is essential: the gated repo answers 302 to a signed CDN URL, and
        # without it curl writes the 1146-byte redirect body into the part.
        # The range is absolute within the remote file, so a part holding sz
        # bytes resumes at lo+sz.
        #
        # Partial transfers are committed rather than discarded: the bytes of a
        # Range response are a valid prefix for that offset, so whatever arrived
        # before a timeout is still usable and the next round asks for a shorter
        # range. The http_code guard keeps error pages out of the part.
        (
          code=$(curl -4 -sSL -K "$CFG" --retry 5 --retry-delay 5 \
                   --retry-all-errors --connect-timeout 20 --max-time 600 \
                   -r "$((lo + sz))-$hi" -o "$PARTS/p$i.add" \
                   -w '%{http_code}' "$url" 2>/dev/null)
          if { [ "$code" = "206" ] || [ "$code" = "200" ]; } && [ -s "$PARTS/p$i.add" ]; then
            cat "$PARTS/p$i.add" >> "$PARTS/p$i"
          else
            echo "  part $i: http=$code, discarded $(stat -c %s "$PARTS/p$i.add" 2>/dev/null || echo 0) B"
          fi
          rm -f "$PARTS/p$i.add"
        ) &
      fi
    done
    wait
    tot=0
    for i in $(seq 0 $((CONNS - 1))); do
      sz=$(stat -c %s "$PARTS/p$i" 2>/dev/null || echo 0); tot=$((tot + sz))
    done
    echo "round $round: $tot / $total ($(( tot * 100 / total ))%)  $(date '+%T')"
    [ "$done_all" = 1 ] && break
    [ "$tot" -ge "$total" ] && break
    # A round that adds under 64 KB across all 16 connections means the
    # transfer is broken rather than slow; bail out instead of looping.
    # Rounds are capped at 600s of transfer, so a slow-but-working round
    # still moves megabytes.
    if [ "$((tot - prev_tot))" -lt 65536 ]; then
      stall=$((stall + 1))
      if [ "$stall" -ge 3 ]; then
        echo "FETCH_FAILED: three consecutive rounds added under 64 KB (last $((tot - prev_tot)) B)"
        return 1
      fi
    else
      stall=0
    fi
    prev_tot=$tot
  done

  # Verify every part, then assemble, freeing each part as it is appended so
  # peak disk stays near total + one chunk rather than 2x total.
  for i in $(seq 0 $((CONNS - 1))); do
    lo=$((i * chunk)); hi=$((lo + chunk - 1))
    [ "$hi" -ge "$total" ] && hi=$((total - 1))
    want=$((hi - lo + 1))
    sz=$(stat -c %s "$PARTS/p$i" 2>/dev/null || echo 0)
    [ "$sz" = "$want" ] || { echo "FETCH_FAILED: part $i is $sz, want $want"; return 1; }
  done
  echo "all parts verified, assembling"
  : > "$dest"
  for i in $(seq 0 $((CONNS - 1))); do
    cat "$PARTS/p$i" >> "$dest" && rm -f "$PARTS/p$i"
  done
  have=$(stat -c %s "$dest" 2>/dev/null || echo 0)
  [ "$have" = "$total" ] || { echo "FETCH_FAILED: assembled $have / $total"; return 1; }
  echo "ok $(basename "$dest") ($total)"
}

# 1. CLIP ViT-H-14, non-gated and fast (seva/modules/conditioner.py)
fetch_simple "$W/clip/open_clip_model.safetensors" 3944517836 \
  "$MIRROR/laion/CLIP-ViT-H-14-laion2B-s32B-b79K/resolve/main/open_clip_model.safetensors" || exit 1

# 2. SEVA v1.1 UNet, gated and throttled -> chunked
fetch_chunked "$W/modelv1.1.safetensors" 5056009640 \
  "$MIRROR/stabilityai/stable-virtual-camera/resolve/main/modelv1.1.safetensors" || exit 1

rmdir "$PARTS" 2>/dev/null
echo "--- final ---"
find "$W" -type f -printf "%s  %p\n" | sort -rn
echo "disk: $(df -h / | tail -1)"
echo "NOTE: the SD2.1-base VAE is still missing; stabilityai/stable-diffusion-2-1-base"
echo "      returns 404 on this mirror and needs a separate source."
echo "FETCH_DONE"
