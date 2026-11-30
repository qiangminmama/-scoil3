#!/usr/bin/env bash
# Reclaim disk on GPU host A. Run every 30 min by scoil3-janitor.timer.
#
# Deletion rule: only remove data that is (a) a pure cache, or (b) regenerable
# from inputs that are still on disk. Camera poses are never removed, because
# app/runner.py resumes a job from the parent's sparse model to avoid repeating
# ~46 min of feature matching; deleting them would turn a cheap rerun into a
# full one.
#
# Never touched:
#   /opt/wm/weights/**         model weights (SEVA 5.1 GB + CLIP 3.9 GB)
#   /opt/wm/src/**             source trees
#   $JANITOR_PROTECT           job ids that must stay intact (A/B baselines)
#   any workspace with a live pipeline process, or touched < QUIET_MINUTES ago
#   any workspace without result.json (it may be mid-run)
#   */colmap/sparse, */undistorted/sparse   camera poses (small, expensive)
#   the newest KEEP_MESHES mvs/mesh.glb     deliverables the runner may fetch
#
# Env: DRY=1 to report without deleting.
# Log: /var/log/scoil3-janitor.log (rotated at 1 MB)
set -uo pipefail

LOG=/var/log/scoil3-janitor.log
JOBS=/root/spatialforge-rebuild/jobs
QUIET_MINUTES=${JANITOR_QUIET_MINUTES:-45}
KEEP_MESHES=${JANITOR_KEEP_MESHES:-3}
# Quality baseline for the OpenMVS GPU A/B: job 86bc00af is the 76-image run
# whose timings and mesh.glb every comparison is measured against.
PROTECT=${JANITOR_PROTECT:-86bc00af296d45dea88d35119a15d47f}
DRY=${DRY:-0}

[ -f "$LOG" ] && [ "$(stat -c %s "$LOG" 2>/dev/null || echo 0)" -gt 1048576 ] && mv -f "$LOG" "$LOG.1"
exec >>"$LOG" 2>&1
echo "=== $(date '+%F %T') janitor start (dry=$DRY, protect=$PROTECT)"

before_kb=$(df -Pk / | awk 'NR==2{print $4}')
freed_kb=0

LIVE=$(for p in /proc/[0-9]*/cmdline; do
  tr '\0' '\n' < "$p" 2>/dev/null | grep -oE "$JOBS/[0-9a-f]+" || true
done | sort -u)
[ -n "$LIVE" ] && { echo "live workspaces:"; printf '  %s\n' $LIVE; }

skip_ws() {
  local ws="$1" id
  id=$(basename "$ws")
  [ -n "$LIVE" ] && printf '%s\n' "$LIVE" | grep -qxF "$ws" && { echo "  skip (live): $id"; return 0; }
  printf '%s\n' "$PROTECT" | tr ', ' '\n' | grep -qxF "$id" && { echo "  skip (protected): $id"; return 0; }
  [ -f "$ws/result.json" ] || { echo "  skip (no result.json, may be mid-run): $id"; return 0; }
  [ -n "$(find "$ws" -maxdepth 2 -newermt "-${QUIET_MINUTES} minutes" -print -quit 2>/dev/null)" ] \
    && { echo "  skip (active < ${QUIET_MINUTES}m): $id"; return 0; }
  return 1
}

rm_path() {
  local target="$1" size
  [ -e "$target" ] || return 0
  size=$(du -sk "$target" 2>/dev/null | cut -f1); size=${size:-0}
  if [ "$DRY" = 1 ]; then
    echo "  would free $(( size / 1024 )) MB: $target"
  else
    rm -rf -- "$target" && echo "  freed $(( size / 1024 )) MB: $target" || return 0
  fi
  freed_kb=$(( freed_kb + size ))
}

# ---------- 1. regenerable MVS intermediates of finished jobs ----------
# Depth maps and the dense cloud are the largest products; a rerun rebuilds them
# from source.zip plus the retained sparse model.
echo "-- finished-job intermediates"
for ws in "$JOBS"/*/; do
  ws=${ws%/}
  [ -d "$ws" ] || continue
  skip_ws "$ws" && continue
  echo "  cleaning: $(basename "$ws")"
  for victim in \
      "$ws/mvs/depth_maps" \
      "$ws/mvs/scene_dense.ply" "$ws/mvs/scene_dense.mvs" \
      "$ws/mvs/scene.mvs" "$ws/mvs/scene_mesh.mvs" "$ws/mvs/scene_refined.mvs" \
      "$ws/mvs/scene_mesh.ply" "$ws/mvs/scene_refined.ply" \
      "$ws/mvs/mesh_unfiltered.glb" "$ws/mvs/mesh_unfiltered.png" \
      "$ws/undistorted/images" "$ws/images" "$ws/masks" \
      "$ws/colmap/database.db" "$ws/colmap/database.db-wal" "$ws/colmap/database.db-shm"; do
    rm_path "$victim"
  done
  while IFS= read -r -d '' f; do rm_path "$f"; done \
    < <(find "$ws/mvs" -maxdepth 1 -name '*.dmap' -print0 2>/dev/null)
done

# ---------- 2. stale deliverables ----------
# mesh.glb is 140-200 MB each and the runner has already downloaded it into the
# local outputs/ directory; keep only the newest few as a remote fallback.
echo "-- stale mesh.glb (keeping newest $KEEP_MESHES)"
while read -r f; do
  [ -n "$f" ] || continue
  ws=$(dirname "$(dirname "$f")")
  id=$(basename "$ws")
  [ -n "$LIVE" ] && printf '%s\n' "$LIVE" | grep -qxF "$ws" && continue
  printf '%s\n' "$PROTECT" | tr ', ' '\n' | grep -qxF "$id" && continue
  rm_path "$f"
done < <(ls -t "$JOBS"/*/mvs/mesh.glb 2>/dev/null | tail -n +$((KEEP_MESHES + 1)))

# ---------- 3. pure caches ----------
echo "-- caches"
rm_path /root/.cache/pip
if [ "$DRY" != 1 ]; then
  apt-get clean -qq 2>/dev/null
  journalctl --vacuum-size=50M >/dev/null 2>&1
fi
while IFS= read -r -d '' f; do rm_path "$f"; done \
  < <(find /tmp -maxdepth 1 -mtime +1 \( -name 'tmp*' -o -name '*.tar.gz' \) -print0 2>/dev/null)

# ---------- 4. build artifacts, only when idle ----------
# Two tiers, because these differ in how expensive they are to recreate:
#   *.gch  precompiled headers, ~300 MB each here, regenerate in ~1 min
#   *.o + CMakeFiles  object files, a full relink/rebuild to recreate
# Object files are only touched once a tree has been idle for 6 h, so an
# in-progress port can still relink incrementally.
echo "-- build trees"
if pgrep -x 'cc1plus|cc1|nvcc|cicc|cmake|ninja|make|ld' >/dev/null 2>&1; then
  echo "  skip: a build is running"
else
  for b in /root/openMVS-2/build-linux /opt/mvs-cuda/build; do
    [ -d "$b" ] || continue
    printf '%s\n' "${JANITOR_BUILD_PROTECT:-}" | tr ', ' '\n' | grep -qxF "$b" \
      && { echo "  skip (protected build): $b"; continue; }
    if [ -z "$(find "$b" -newermt '-2 hours' -print -quit 2>/dev/null)" ]; then
      while IFS= read -r -d '' f; do rm_path "$f"; done \
        < <(find "$b" -name '*.gch' -print0 2>/dev/null)
    else
      echo "  skip gch (active < 2h): $b"
    fi
    if [ -n "$(find "$b" -newermt '-6 hours' -print -quit 2>/dev/null)" ]; then
      echo "  skip objects (active < 6h): $b"
      continue
    fi
    while IFS= read -r -d '' f; do rm_path "$f"; done \
      < <(find "$b" -name '*.o' -print0 2>/dev/null)
    while IFS= read -r -d '' d; do rm_path "$d"; done \
      < <(find "$b" -type d -name 'CMakeFiles' -print0 2>/dev/null)
  done
fi

after_kb=$(df -Pk / | awk 'NR==2{print $4}')
echo "=== $(date '+%F %T') done: avail $((before_kb/1024)) MB -> $((after_kb/1024)) MB"
df -h / | tail -1
