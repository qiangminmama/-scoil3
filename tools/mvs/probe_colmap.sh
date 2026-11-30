# Can COLMAP use the GPU on this host, and if not, what would it take?
echo '== which colmap is in use'
ls -l /usr/local/bin/colmap-cuda
command -v colmap; colmap --version 2>&1 | head -3
dpkg -l colmap 2>/dev/null | tail -2

echo
echo '== was it built with CUDA? (CUDA build advertises gpu_index / exposes SiftGPU)'
ldd "$(command -v colmap)" 2>/dev/null | grep -icE 'libcuda|cudart' | sed 's/^/  cuda libs linked: /'
strings -a "$(readlink -f "$(command -v colmap)")" 2>/dev/null | grep -oE 'SiftGPU|CUDA not supported|without CUDA|CUDA_ENABLED|cuda' | sort -u | head
echo '  -- does feature_extractor accept use_gpu?'
colmap feature_extractor --help 2>&1 | grep -iE 'use_gpu|gpu_index' | head -4
echo '  -- what does it say when forced to GPU?'
timeout 30 colmap feature_extractor --database_path /tmp/_probe.db --image_path /tmp --SiftExtraction.use_gpu 1 2>&1 | grep -iE 'cuda|gpu|error|not supported' | head -5
rm -f /tmp/_probe.db

echo
echo '== any other colmap binary on the box?'
find / -xdev -type f -name 'colmap*' -perm -u+x 2>/dev/null | head
ls -d /root/colmap* /opt/colmap* 2>/dev/null

echo
echo '== build deps for a CUDA COLMAP'
for p in libceres-dev libfreeimage-dev libgoogle-glog-dev libgflags-dev libsqlite3-dev \
         libboost-all-dev libmetis-dev libflann-dev liblz4-dev qtbase5-dev libglew-dev; do
  printf '  %-26s %s\n' "$p" "$(dpkg -s $p 2>/dev/null | awk '/^Status/{print $NF}' || echo -)"
done
echo
echo '== vocab tree available? (would cut matching pairs without touching SIFT)'
ls -la /root/*.bin /opt/wm/data/*vocab* 2>/dev/null | head
echo
echo '== resources'
nproc; free -g | head -2; df -h / | tail -1
nvidia-smi --query-gpu=name,memory.total,utilization.gpu --format=csv,noheader
