echo '== did the new .cu files actually compile?'
find /opt/mvs-cuda/build -name 'TextureMeshCUDA*.o' -o -name 'MeshCompactionCUDA*.o' -o -name 'PatchMatchCUDA*.o' | while read -r f; do
  printf '  %8d  %s\n' "$(stat -c %s "$f")" "$f"
done
echo
echo '== kernels present in libMVS.a?'
AR=$(find /opt/mvs-cuda/build -name 'libMVS.a' | head -1)
echo "lib: $AR"
nm -C "$AR" 2>/dev/null | grep -cE 'TextureMeshCUDA(Rasterize|Accumulate|LBP|CG|Pack|Atlas|BatchPoisson|FindContainingPatches)'
nm -C "$AR" 2>/dev/null | grep -E ' T TextureMeshCUDA' | sed 's/^/  /'
echo
echo '== which arch did the kernels get built for? (want sm_86 only)'
cuobjdump --list-elf /opt/mvs-cuda/build/bin/DensifyPointCloud 2>/dev/null | head -5
strings -a /opt/mvs-cuda/build/bin/DensifyPointCloud | grep -oE '\.target sm_[0-9]+' | sort -u
echo
echo '== compare with the production binary (3 archs, JIT on this GPU)'
strings -a /usr/local/bin/DensifyPointCloud | grep -oE '\.target sm_[0-9]+' | sort -u
echo
echo '== any CUDA warnings in the build log?'
grep -iE 'warning|error' /opt/mvs-cuda/build.log | grep -viE 'deprecated|CGAL_DATA_DIR' | head -10
