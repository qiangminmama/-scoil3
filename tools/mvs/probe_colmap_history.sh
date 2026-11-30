echo '===== /root/colmap_install.sh'
cat /root/colmap_install.sh 2>/dev/null
echo
echo '===== colmap_install.log (last 40, plus any error)'
tail -40 /root/colmap_install.log 2>/dev/null
echo '--- errors in it ---'
grep -inE 'error|fatal|cannot|not found|failed' /root/colmap_install.log 2>/dev/null | tail -15
echo
echo '===== colmap2.log (last 30 + errors)'
tail -30 /root/colmap2.log 2>/dev/null
grep -inE 'error|fatal|cannot|not found|failed' /root/colmap2.log 2>/dev/null | tail -15
echo
echo '===== colmap_check.sh'
cat /root/colmap_check.sh 2>/dev/null
echo
echo '===== any leftover colmap source tree?'
find / -xdev -maxdepth 4 -type d -iname 'colmap*' 2>/dev/null | head
echo
echo '===== how the pipeline currently calls colmap'
grep -nE 'use_gpu|COLMAP_GPU|SiftExtraction|SiftMatching|ba_use_gpu' \
  /root/spatialforge-rebuild/jobs/86bc00af296d45dea88d35119a15d47f/pipeline.sh | head -20
