# Read-only: can we build OpenMVS v2.1.0 with CUDA on this box, and would the
# RefineMesh CUDA path (NVRTC-compiled kernels) actually be able to run?
echo '== NVRTC present? (SceneRefineCUDA compiles its kernels at runtime)'
ls -la /usr/local/cuda/lib64/libnvrtc.so* 2>/dev/null | head -3
ldconfig -p 2>/dev/null | grep -i nvrtc | head -3 || echo '(libnvrtc not in ldconfig cache)'
echo '-- does the v21 CUDA wrapper use nvrtc?'
grep -nE 'nvrtc|KernelRT' /opt/wm/src/openMVS_v21/libs/Common/CUDA.h 2>/dev/null | head -6
grep -rn 'nvrtc' /opt/wm/src/openMVS_v21/libs/Common/CMakeLists.txt /opt/wm/src/openMVS_v21/CMakeLists.txt 2>/dev/null | head

echo
echo '== how does RefineMesh choose CPU vs CUDA? (-2 default means CPU)'
grep -nE 'cuda|CUDA' /opt/wm/src/openMVS_v21/apps/RefineMesh/RefineMesh.cpp 2>/dev/null | head -12

echo
echo '== toolchain compatibility for a CUDA build'
nvcc --version 2>/dev/null | tail -2
/usr/local/cuda/bin/nvcc --version 2>/dev/null | tail -2
echo "cmake: $(cmake --version | head -1)  (OpenMVS v2.1 wants >=3.15; CUDA lang support fine)"
echo "gcc: $(gcc -dumpversion)  (CUDA 12.8 supports gcc<=13)"
echo 'CMAKE_CUDA_ARCHITECTURES target for RTX 3080 = 86'

echo
echo '== build deps already installed? (a rebuild must not pull new apt packages)'
for p in libcgal-dev libopencv-dev libeigen3-dev libboost-program-options-dev libglew-dev; do
  printf '  %-34s %s\n' "$p" "$(dpkg -s $p 2>/dev/null | awk '/^Status/{print $NF}')"
done
echo -n '  VCG for v21: '; ls -d /root/VCG /opt/wm/src/vcg* 2>/dev/null | tr '\n' ' '; echo

echo
echo '== space: what a build + one 76-image run would need'
echo '  build dir (objects+bins) ~2.5G, one 76-img run at level 1 ~1.5-2G'
df -h / | tail -1
echo '-- biggest reclaimable items:'
du -sh /root/spatialforge-rebuild/jobs/*/mvs/mesh*.glb 2>/dev/null | sort -h | tail -6
du -sh /root/openMVS-2 /usr/local/bin/OpenMVS /opt/wm/out /root/.cache 2>/dev/null
