# Read-only survey of the OpenMVS install on host A: binaries, build flags, CUDA state.
echo '== binaries on PATH / common dirs'
for b in DensifyPointCloud ReconstructMesh RefineMesh TextureMesh InterfaceCOLMAP; do
  p=$(command -v $b 2>/dev/null)
  echo "-- $b: ${p:-not-on-PATH}"
done
find /opt /usr/local -maxdepth 6 -type f -name 'DensifyPointCloud' 2>/dev/null

echo
echo '== source trees'
ls -d /opt/wm/src/openMVS* /opt/wm/src/*openmvs* 2>/dev/null
for d in /opt/wm/src/openMVS_v21; do
  echo "-- $d"
  ls "$d"
  git -C "$d" log --oneline -1 2>/dev/null || echo "(not a git checkout)"
done

echo
echo '== build dirs and cmake cache (CUDA-relevant vars)'
for c in $(find /opt/wm/src -maxdepth 4 -name CMakeCache.txt 2>/dev/null); do
  echo "-- $c"
  grep -iE '^(CMAKE_BUILD_TYPE|OpenMVS_USE_CUDA|_USE_CUDA|CUDA_TOOLKIT_ROOT_DIR|CMAKE_CUDA_COMPILER|CMAKE_CUDA_ARCHITECTURES|OpenMVS_USE_OPENMP|CMAKE_CXX_FLAGS|VCG_ROOT|CMAKE_INSTALL_PREFIX)' "$c"
done

echo
echo '== does the installed binary contain CUDA?'
B=$(command -v DensifyPointCloud || find /opt /usr/local -maxdepth 6 -type f -name DensifyPointCloud 2>/dev/null | head -1)
echo "binary: $B"
if [ -n "$B" ]; then
  ls -la "$B"
  ldd "$B" 2>/dev/null | grep -iE 'cuda|cudart|nvrtc' || echo "(no CUDA libs linked)"
  strings -a "$B" 2>/dev/null | grep -iE 'PatchMatchCUDA|cuda-device|CUDA device|--cuda' | sort -u | head -20
  echo '-- advertised options mentioning cuda/threads/resolution:'
  timeout 30 "$B" --help 2>&1 | grep -iE 'cuda|thread|resolution|number-views|estimate|fusion' | head -40
fi

echo
echo '== toolchain'
nvcc --version 2>/dev/null | tail -2 || echo "(no nvcc on PATH)"
ls -d /usr/local/cuda* 2>/dev/null
cmake --version | head -1; g++ --version | head -1
nproc; free -g | head -2
nvidia-smi --query-gpu=name,compute_cap,memory.total,driver_version --format=csv,noheader
echo '== disk'
df -h / /opt 2>/dev/null | sort -u
