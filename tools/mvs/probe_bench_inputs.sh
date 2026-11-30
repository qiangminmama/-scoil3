# Read-only: which build produced /usr/local/bin, and do fixed benchmark inputs still exist?
echo '== CMakeCache of /root/openMVS-2/build-linux (the deploy-script build)'
grep -iE '^(CMAKE_BUILD_TYPE|OpenMVS_USE_CUDA|OpenMVS_USE_OPENMP|CMAKE_CUDA_ARCHITECTURES|CMAKE_CUDA_COMPILER|CMAKE_CXX_FLAGS_RELEASE|CMAKE_INSTALL_PREFIX|VCG_ROOT|CMAKE_HOME_DIRECTORY)' \
  /root/openMVS-2/build-linux/CMakeCache.txt 2>/dev/null
echo '-- did that build actually produce binaries?'
ls -la /root/openMVS-2/build-linux/bin 2>/dev/null | head -8

echo
echo '== so where did /usr/local/bin come from? compare build timestamps'
stat -c '%n  %y' /usr/local/bin/DensifyPointCloud /usr/local/bin/OpenMVS/DensifyPointCloud 2>/dev/null
ls -la /usr/local/bin/OpenMVS 2>/dev/null | head
echo '-- install manifest left behind by make install?'
find / -maxdepth 6 -name 'install_manifest.txt' -path '*[oO]pen*' 2>/dev/null | head

echo
echo '== fixed benchmark inputs still on disk (76-image job)'
J=/root/spatialforge-rebuild/jobs/86bc00af296d45dea88d35119a15d47f
du -sh $J 2>/dev/null
ls -la $J/mvs/*.mvs $J/mvs/*.ply 2>/dev/null
echo '-- depth maps retained?'
ls $J/mvs/depth*.dmap 2>/dev/null | wc -l
echo '-- undistorted images (lets us rerun from interface onward)'
ls $J/undistorted/images 2>/dev/null | wc -l
du -sh $J/undistorted 2>/dev/null
echo '-- final mesh + quality report (the quality baseline)'
ls -la $J/mvs/mesh.glb $J/quality-report.json 2>/dev/null
cat $J/quality-report.json 2>/dev/null

echo
echo '== other job with dense data'
for j in cb744ec03d5849b3bebbfaa09e3cb1f8 08ed823fe8764b53888aef6288a9c367; do
  echo "-- $j"; ls -la /root/spatialforge-rebuild/jobs/$j/mvs/*.mvs 2>/dev/null
done
df -h /
