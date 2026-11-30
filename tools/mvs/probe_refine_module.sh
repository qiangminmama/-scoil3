S=/opt/wm/src/openMVS_v21/libs/MVS
echo '== is SceneRefineCUDA.cpp even compiled into the library?'
grep -nE 'SceneRefineCUDA|PatchMatchCUDA|\.cu\b|CUDA' $S/CMakeLists.txt 2>/dev/null | head -20
echo
echo '== how is `module` obtained in SceneRefineCUDA.cpp (lines 2090-2130)?'
sed -n '2090,2130p' $S/SceneRefineCUDA.cpp
echo
echo '== where does the kernel source text come from? search the whole tree'
grep -rln 'ProjectMesh' /opt/wm/src/openMVS_v21/ 2>/dev/null
echo
echo '== KernelRT / module-loading API in UtilCUDA'
grep -nE 'class KernelRT|CUresult Reset|ptxJIT|cuModuleLoad|nvrtc|LoadModule|CompileProgram|STRINGIFY' \
  /opt/wm/src/openMVS_v21/libs/Common/UtilCUDA.h /opt/wm/src/openMVS_v21/libs/Common/UtilCUDA.cpp 2>/dev/null | head -20
echo
echo '== top-of-file guard of SceneRefineCUDA.cpp'
sed -n '1,45p' $S/SceneRefineCUDA.cpp | grep -nE '#if|#define|#include|_USE_CUDA|DEFINE_'
