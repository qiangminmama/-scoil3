#!/usr/bin/env bash
# Build COLMAP with CUDA into an isolated prefix on host A.
#
# Why: the apt build is `COLMAP 3.7 ... without CUDA`, so the pipeline runs with
# SF_COLMAP_GPU=0 and SfM is pure CPU. Measured on the 76-image job:
#   feature extraction  226 s
#   exhaustive matching ~37 min   <- GPU sat at 0% the whole time
#   mapping             ~6 min
# That is ~73% of a cold job, versus 21 min for all of OpenMVS. Moving SIFT and
# matching onto the 3080 is the single largest wall-clock win available, and it
# is upstream COLMAP's own default code path (use_gpu defaults to 1).
#
# Installs to /opt/colmap-cuda/bin; /usr/bin/colmap is left alone so the old
# behaviour stays reachable and A/B stays honest.
# Progress: /opt/colmap-cuda/build.log  markers COLMAP_BUILD_OK / _FAILED
set -uo pipefail

PREFIX=/opt/colmap-cuda
SRC=$PREFIX/src
BUILD=$PREFIX/build
LOG=$PREFIX/build.log
CUDA_HOME=/usr/local/cuda-12.8
# 3.8 is the last release that pairs cleanly with Ceres 2.0 (what Ubuntu 22.04
# ships) while supporting CMAKE_CUDA_ARCHITECTURES for CUDA 12.
VER=3.8

mkdir -p "$PREFIX"
exec >>"$LOG" 2>&1
echo "=== $(date '+%F %T') colmap cuda build start"

echo "-- missing build deps"
export DEBIAN_FRONTEND=noninteractive
need=""
for p in libsqlite3-dev libceres-dev libfreeimage-dev libgoogle-glog-dev \
         libgflags-dev libboost-all-dev libglew-dev libeigen3-dev \
         libflann-dev liblz4-dev libmetis-dev; do
  dpkg -s "$p" >/dev/null 2>&1 || need="$need $p"
done
echo "   need:${need:- none}"
if [ -n "$need" ]; then
  apt-get update -qq -o Acquire::Languages=none -o Acquire::Retries=3 || true
  apt-get install -y -qq $need || { echo "COLMAP_BUILD_FAILED: apt install"; exit 1; }
fi

echo "-- source $VER"
if [ ! -f "$SRC/CMakeLists.txt" ]; then
  rm -rf "$SRC"; mkdir -p "$SRC"
  ok=0
  for url in \
    "https://ghfast.top/https://github.com/colmap/colmap/archive/refs/tags/$VER.tar.gz" \
    "https://codeload.github.com/colmap/colmap/tar.gz/refs/tags/$VER"; do
    rm -f /tmp/colmap.tar.gz
    echo "   from $url"
    if curl -sSL --retry 3 --speed-limit 20000 --speed-time 40 -o /tmp/colmap.tar.gz "$url" \
       && tar -tzf /tmp/colmap.tar.gz >/dev/null 2>&1; then ok=1; break; fi
  done
  [ "$ok" = 1 ] || { echo "COLMAP_BUILD_FAILED: source download"; exit 1; }
  tar -xzf /tmp/colmap.tar.gz -C "$SRC" --strip-components=1 || { echo "COLMAP_BUILD_FAILED: extract"; exit 1; }
  rm -f /tmp/colmap.tar.gz
fi
grep -m1 -E 'COLMAP_VERSION|project\(' "$SRC/CMakeLists.txt" || true

echo "-- configure (headless: no Qt; CUDA for sm_86)"
export PATH="$CUDA_HOME/bin:$PATH"
rm -rf "$BUILD"; mkdir -p "$BUILD"
cmake -S "$SRC" -B "$BUILD" \
  -DCMAKE_BUILD_TYPE=Release \
  -DCUDA_ENABLED=ON \
  -DCMAKE_CUDA_COMPILER="$CUDA_HOME/bin/nvcc" \
  -DCMAKE_CUDA_ARCHITECTURES=86 \
  -DGUI_ENABLED=OFF \
  -DTESTS_ENABLED=OFF \
  -DOPENGL_ENABLED=OFF \
  -DCMAKE_INSTALL_PREFIX="$PREFIX" 2>&1 | tail -30
grep -iE '^(CUDA_ENABLED|GUI_ENABLED|CMAKE_CUDA_COMPILER|CMAKE_CUDA_ARCHITECTURES|CMAKE_BUILD_TYPE):' \
  "$BUILD/CMakeCache.txt" || { echo "COLMAP_BUILD_FAILED: configure"; exit 1; }

echo "-- build"
if cmake --build "$BUILD" --parallel 7 2>&1 | tail -25; then
  cmake --install "$BUILD" 2>&1 | tail -5
  echo "-- result"
  "$PREFIX/bin/colmap" -h 2>&1 | head -3
  if "$PREFIX/bin/colmap" -h 2>&1 | head -3 | grep -q 'with CUDA'; then
    echo COLMAP_BUILD_OK
  else
    echo "COLMAP_BUILD_FAILED: built but reports no CUDA"
  fi
else
  echo COLMAP_BUILD_FAILED
fi
df -h / | tail -1
