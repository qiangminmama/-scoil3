echo '== which tree is complete? (needs build/Utils.cmake)'
for d in /opt/wm/src/openMVS_v21 /root/openMVS-2; do
  echo "-- $d"
  ls -d "$d/build" 2>/dev/null && ls "$d/build" | head
  grep -E 'OpenMVS_(MAJOR|MINOR|PATCH)_VERSION' "$d/CMakeLists.txt" 2>/dev/null | head -3
  git -C "$d" describe --tags 2>/dev/null || echo '  (no git)'
done
echo
echo '== do the two trees differ in libs/MVS?'
diff -rq /opt/wm/src/openMVS_v21/libs/MVS /root/openMVS-2/libs/MVS 2>&1 | head -20
echo
echo '== does openMVS-2 carry the CUDA sources + the arch line?'
ls /root/openMVS-2/libs/MVS/*.cu 2>/dev/null
grep -n 'CUDA_ARCHITECTURES' /root/openMVS-2/libs/MVS/CMakeLists.txt
grep -n 'minCommonCameras' /root/openMVS-2/libs/MVS/SceneTexture.cpp | head -3
