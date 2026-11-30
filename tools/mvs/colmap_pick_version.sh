#!/usr/bin/env bash
# Find the newest COLMAP tag that (a) no longer uses the CUDA-12-removed
# `texture<>` reference API in SiftGPU and (b) configures against the Ceres
# this host has (2.0.0). Configure only -- no compiling, so this is minutes.
set -uo pipefail
CUDA_HOME=/usr/local/cuda-12.8
export PATH="$CUDA_HOME/bin:$PATH"
WORK=/opt/colmap-cuda/try
mkdir -p "$WORK"

for v in 3.11.1 3.10 3.9; do
  echo "================ COLMAP $v"
  S=$WORK/$v
  if [ ! -f "$S/CMakeLists.txt" ]; then
    rm -rf "$S"; mkdir -p "$S"
    got=0
    for url in \
      "https://ghfast.top/https://github.com/colmap/colmap/archive/refs/tags/$v.tar.gz" \
      "https://codeload.github.com/colmap/colmap/tar.gz/refs/tags/$v"; do
      rm -f /tmp/c.tgz
      if curl -sSL -m 180 --retry 2 -o /tmp/c.tgz "$url" && tar -tzf /tmp/c.tgz >/dev/null 2>&1; then
        got=1; break
      fi
    done
    [ "$got" = 1 ] || { echo "  download failed"; continue; }
    tar -xzf /tmp/c.tgz -C "$S" --strip-components=1 && rm -f /tmp/c.tgz
  fi

  PCU=$(find "$S" -name ProgramCU.cu | head -1)
  echo "  ProgramCU.cu: ${PCU:-missing}"
  if [ -n "$PCU" ]; then
    echo -n "    legacy texture<> refs : "; grep -c '^[[:space:]]*texture<' "$PCU"
    echo -n "    cudaTextureObject_t   : "; grep -c 'cudaTextureObject_t' "$PCU"
  fi
  echo -n "  ceres find_package: "; grep -ihE 'find_package\(Ceres' -r "$S/CMakeLists.txt" "$S/cmake" 2>/dev/null | head -2 | tr '\n' ' '; echo

  echo "  -- configure"
  rm -rf "$S/b"
  cmake -S "$S" -B "$S/b" \
    -DCMAKE_BUILD_TYPE=Release -DCUDA_ENABLED=ON \
    -DCMAKE_CUDA_COMPILER="$CUDA_HOME/bin/nvcc" -DCMAKE_CUDA_ARCHITECTURES=86 \
    -DGUI_ENABLED=OFF -DTESTS_ENABLED=OFF -DOPENGL_ENABLED=OFF \
    -DFETCH_POSELIB=OFF -DFETCH_FAISS=OFF \
    -DCMAKE_INSTALL_PREFIX=/opt/colmap-cuda >"$S/configure.log" 2>&1
  if grep -q 'Generating done' "$S/configure.log"; then
    echo "    CONFIGURE_OK"
    grep -iE 'Enabling CUDA|Ceres|Disabling GUI' "$S/configure.log" | head -4 | sed 's/^/      /'
    echo "    >>> usable version: $v"
    echo "$v" > /opt/colmap-cuda/PICKED
    break
  else
    echo "    CONFIGURE_FAILED"
    grep -iE 'CMake Error|Could not find|required|version' "$S/configure.log" | head -8 | sed 's/^/      /'
  fi
done
echo
echo "picked: $(cat /opt/colmap-cuda/PICKED 2>/dev/null || echo none)"
df -h / | tail -1
