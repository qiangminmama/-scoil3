# Decisive question: can RefineMesh's CUDA path actually run? It uses CUDA::KernelRT,
# which must compile kernels somehow (NVRTC or offline PTX). Find its definition.
echo '== where is KernelRT defined?'
grep -rln 'KernelRT' /opt/wm/src/openMVS_v21/libs/ 2>/dev/null
echo
echo '== its implementation (compile mechanism)'
grep -rnE 'class KernelRT|nvrtc|cuModuleLoadData|cuLinkCreate|Reset\(|ptx|PTX|NVRTC' \
  /opt/wm/src/openMVS_v21/libs/Common/CUDA.h /opt/wm/src/openMVS_v21/libs/Common/CUDA.cpp 2>/dev/null | head -25
echo
echo '== how SceneRefineCUDA supplies kernel source'
grep -nE 'KernelRT|\.Reset|STRINGIFY|R"|__global__|const char\* const g' \
  /opt/wm/src/openMVS_v21/libs/MVS/SceneRefineCUDA.cpp 2>/dev/null | head -20
echo
echo '== is there a .cu file with the refine kernels?'
ls -la /opt/wm/src/openMVS_v21/libs/MVS/*.cu 2>/dev/null
echo
echo '== RefineMeshCUDA: what makes it return false (-> silent CPU fallback)?'
grep -nE 'RefineMeshCUDA|return false' /opt/wm/src/openMVS_v21/libs/MVS/SceneRefineCUDA.cpp 2>/dev/null | head -20
echo
echo '== does the installed binary carry the kernel source as a string?'
strings -a /usr/local/bin/RefineMesh 2>/dev/null | grep -cE '__global__|extern "C" __global__'
strings -a /usr/local/bin/RefineMesh 2>/dev/null | grep -oE 'nvrtc[A-Za-z]+' | sort -u | head
