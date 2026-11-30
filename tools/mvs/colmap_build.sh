#!/usr/bin/env bash
# Build COLMAP 3.11.1 with CUDA into /opt/colmap-cuda. Detached; an SSH drop
# cannot kill it. Markers: COLMAP_BUILD_OK / COLMAP_BUILD_FAILED in build.log.
#
# 3.11.1 is the version chosen by colmap_pick_version.sh: its SiftGPU uses
# cudaTextureObject_t (CUDA 12 removed the texture<> reference API that 3.8
# used) and it still configures against the Ceres 2.0.0 Ubuntu 22.04 ships.
PREFIX=/opt/colmap-cuda
SRC=$PREFIX/try/3.11.1
BUILD=$SRC/b
LOG=$PREFIX/build.log
CUDA_HOME=/usr/local/cuda-12.8

reclaim() {
  echo "-- reclaiming disk before a 3-4 GB build"
  # the failed 3.8 attempt
  rm -rf "$PREFIX/src" "$PREFIX/build"
  # precompiled headers of the OpenMVS tree: ~350 MB each, regenerate in ~1 min
  find /opt/mvs-cuda/build -name '*.gch' -delete 2>/dev/null
  # the abandoned SfM workspace; with GPU COLMAP re-extraction costs ~30 s
  rm -rf /root/spatialforge-rebuild/jobs/gpu-ab-1
  df -h / | tail -1
}

: > "$LOG"
exec >>"$LOG" 2>&1
echo "=== $(date '+%F %T') colmap 3.11.1 cuda build"
reclaim
[ -f "$BUILD/Makefile" ] || { echo "COLMAP_BUILD_FAILED: $BUILD not configured"; exit 1; }

export PATH="$CUDA_HOME/bin:$PATH"
nohup setsid bash -c "
  cd '$BUILD'
  # 6 of 8 cores: leave headroom so progress polling stays responsive
  if cmake --build . --parallel 6 > '$PREFIX/compile.log' 2>&1; then
    cmake --install . >> '$PREFIX/compile.log' 2>&1
    if '$PREFIX/bin/colmap' -h 2>&1 | head -3 | grep -q 'with CUDA'; then
      echo COLMAP_BUILD_OK
    else
      echo 'COLMAP_BUILD_FAILED: installed but reports no CUDA'
    fi
    '$PREFIX/bin/colmap' -h 2>&1 | head -3
  else
    echo COLMAP_BUILD_FAILED
    grep -E 'error:|Error [0-9]' '$PREFIX/compile.log' | head -15
  fi
  df -h / | tail -1
" >> "$LOG" 2>&1 < /dev/null &
sleep 2
echo "build launched; watch $PREFIX/compile.log"
