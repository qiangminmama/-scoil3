# Read-only: for each OpenMVS tool on A, report CUDA linkage, CUDA kernels,
# OpenMP linkage (a non-OpenMP build is single-threaded = the cheapest win),
# and the advertised CUDA/thread options.
for b in DensifyPointCloud ReconstructMesh RefineMesh TextureMesh; do
  B=/usr/local/bin/$b
  echo "===== $b"
  stat -c '  %s bytes, built %y' $B
  echo -n '  links libcuda/cudart: '; ldd $B 2>/dev/null | grep -icE 'libcuda|cudart'
  echo -n '  links libgomp (OpenMP): '; ldd $B 2>/dev/null | grep -ic 'libgomp'
  echo -n '  advertises --cuda-device: '; timeout 30 $B --help 2>&1 | grep -c -- '--cuda-device'
  echo '  cuda/thread options:'
  timeout 30 $B --help 2>&1 | grep -iE 'cuda|max-threads' | sed 's/^/    /'
  echo -n '  distinct CUDA kernels: '
  strings -a $B 2>/dev/null | grep -oE '\.nv\.info\._Z[^ ]*' | sort -u | wc -l
  strings -a $B 2>/dev/null | grep -oE 'PatchMatchCUDA|GpuCompactMesh|CudaFinalize|TextureMeshCUDA|SceneRefineCUDA|MeshCompactionCUDA' | sort -u | sed 's/^/    sym: /'
  echo -n '  OpenMP symbols (GOMP_parallel): '
  nm -D $B 2>/dev/null | grep -c GOMP_parallel || strings -a $B | grep -c GOMP_parallel
done

echo
echo '== OpenMVS source tree / build dir anywhere on the box'
find / -maxdepth 5 -name 'CMakeCache.txt' -path '*[oO]pen[mM][vV][sS]*' 2>/dev/null
ls -d /root/openMVS-2 /root/openMVS* /opt/wm/src/openMVS* 2>/dev/null
echo '-- v21 tree: does it carry the CUDA sources?'
ls /opt/wm/src/openMVS_v21/libs/MVS/ 2>/dev/null | grep -iE 'cuda|PatchMatch'
grep -nE 'OpenMVS_USE_CUDA|_USE_CUDA' /opt/wm/src/openMVS_v21/CMakeLists.txt 2>/dev/null | head
echo '-- version'
grep -rnE 'OpenMVS_MAJOR_VERSION|OpenMVS_MINOR_VERSION|OpenMVS_PATCH_VERSION' /opt/wm/src/openMVS_v21/CMakeLists.txt 2>/dev/null | head -4

echo
echo '== reclaimable space (old job workspaces dominate)'
du -sh /root/spatialforge-rebuild/jobs/* 2>/dev/null | sort -h | tail -12
du -sh /root/spatialforge-rebuild/jobs /opt/wm/weights /opt/wm/src /opt/wm/out 2>/dev/null
df -h /
