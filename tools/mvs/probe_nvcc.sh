echo '== is nvcc anywhere?'
command -v nvcc || echo '(not on PATH)'
ls -la /usr/local/cuda/bin/nvcc /usr/local/cuda-12.8/bin/nvcc 2>&1 | head
find /usr/local/cuda-12.8 -maxdepth 2 -name 'nvcc*' 2>/dev/null | head
echo '-- what IS in cuda-12.8?'
ls /usr/local/cuda-12.8/ 2>/dev/null
du -sh /usr/local/cuda-12.8/* 2>/dev/null | sort -h | tail -6
echo '-- /usr/local/cuda symlink target'
ls -ld /usr/local/cuda /usr/local/cuda-12
echo '-- nvcc from apt?'
dpkg -l 2>/dev/null | grep -iE 'cuda-nvcc|cuda-toolkit|cuda-compiler' | head
echo
echo '== how does OpenMVS CMakeLists detect CUDA? (lines 95-160)'
sed -n '95,160p' /opt/mvs-cuda/src/CMakeLists.txt
echo
echo '== what did cmake record about CUDA?'
grep -iE 'cuda' /opt/mvs-cuda/build/CMakeCache.txt | head -20
echo
echo '== did the previous (Nov 21) CUDA build leave a hint of its toolchain?'
strings -a /usr/local/bin/DensifyPointCloud 2>/dev/null | grep -oE '/usr/local/cuda[^ ]*/bin/[a-z]+|cuda_runtime|release 1[0-9]\.[0-9]' | sort -u | head
