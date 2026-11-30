#!/usr/bin/env bash
# Stage an isolated CUDA OpenMVS build tree at /opt/mvs-cuda.
# Installs nowhere: binaries stay in /opt/mvs-cuda/build/bin so the production
# /usr/local/bin stays untouched and A/B can switch with SF_MVS_DIR.
set -euo pipefail

SRC=/opt/mvs-cuda/src
BUILD=/opt/mvs-cuda/build
PATCH=/opt/mvs-cuda/patch
# /opt/wm/src/openMVS_v21 is missing build/Utils.cmake; /root/openMVS-2 is the
# complete v2.1.0 git tag and its libs/MVS is byte-identical to that tree.
ORIG=/root/openMVS-2

echo "== stage source (v2.1.0, the tree that produced the CUDA /usr/local/bin)"
if [ ! -f "$SRC/CMakeLists.txt" ]; then
  mkdir -p "$SRC"
  # Exclude the old CPU build tree; we build out-of-source elsewhere.
  tar -C "$ORIG" --exclude=build-linux --exclude=.git -cf - . | tar -C "$SRC" -xf -
fi
grep -E 'OpenMVS_(MAJOR|MINOR|PATCH)_VERSION' "$SRC/CMakeLists.txt" | head -3
ls "$SRC/build/Utils.cmake"

echo
echo "== drop in the version-independent CUDA kernels (pure C ABI)"
for f in TextureMeshCUDA.cu TextureMeshCUDA.h MeshCompactionCUDA.cu MeshCompactionCUDA.h; do
  cp -f "$PATCH/$f" "$SRC/libs/MVS/$f"
  echo "  $f -> libs/MVS/"
done

echo
echo "== target this GPU natively (was 50;72;75, RTX 3080 is sm_86)"
sed -i 's/set_target_properties(MVS PROPERTIES CUDA_ARCHITECTURES "50;72;75")/set_target_properties(MVS PROPERTIES CUDA_ARCHITECTURES "86")/' \
  "$SRC/libs/MVS/CMakeLists.txt"
grep -n 'CUDA_ARCHITECTURES' "$SRC/libs/MVS/CMakeLists.txt"

echo
echo "== configure"
# /usr/local/cuda -> /etc/alternatives/cuda resolves to a CUDA 13.x directory
# that ships only config packages (no nvcc), so FindCUDA silently fails and the
# whole build degrades to CPU. Point every CUDA variable at the real 12.8 tree.
CUDA_HOME=/usr/local/cuda-12.8
[ -x "$CUDA_HOME/bin/nvcc" ] || { echo "FATAL: no nvcc at $CUDA_HOME/bin"; exit 1; }
export PATH="$CUDA_HOME/bin:$PATH"
export CUDA_TOOLKIT_ROOT_DIR="$CUDA_HOME"
export CUDACXX="$CUDA_HOME/bin/nvcc"
"$CUDA_HOME/bin/nvcc" --version | tail -2

rm -rf "$BUILD"
mkdir -p "$BUILD"
VCG_ROOT=/root/VCG cmake -S "$SRC" -B "$BUILD" \
  -DCMAKE_BUILD_TYPE=Release \
  -DOpenMVS_USE_CUDA=ON \
  -DOpenMVS_USE_OPENMP=ON \
  -DOpenMVS_MAX_CUDA_COMPATIBILITY=OFF \
  -DVCG_ROOT=/root/VCG \
  -DCUDA_TOOLKIT_ROOT_DIR="$CUDA_HOME" \
  -DCMAKE_CUDA_COMPILER="$CUDA_HOME/bin/nvcc" \
  -DCMAKE_CUDA_ARCHITECTURES=86 \
  -DCMAKE_INSTALL_PREFIX=/opt/mvs-cuda/stage 2>&1 | tail -25

echo
echo "== CUDA must be ON here, not silently skipped"
grep -iE '^(CMAKE_BUILD_TYPE|OpenMVS_USE_CUDA|OpenMVS_USE_OPENMP|CMAKE_CUDA_ARCHITECTURES|CMAKE_CUDA_COMPILER|CUDA_NVCC_EXECUTABLE|CUDA_CUDART_LIBRARY|CMAKE_CXX_FLAGS_RELEASE):' \
  "$BUILD/CMakeCache.txt"
echo
echo "== will the new .cu files be compiled in?"
grep -rn 'LIBRARY_FILES_CUDA' "$SRC/libs/MVS/CMakeLists.txt"
ls "$SRC/libs/MVS"/*.cu
df -h / | tail -1
