# Which COLMAP tag compiles against CUDA 12? Check two things per tag:
#   1. does lib/SiftGPU/ProgramCU.cu still use the removed `texture<>` refs
#   2. what Ceres version it demands (Ubuntu 22.04 ships 2.0.0)
P=https://ghfast.top/https://raw.githubusercontent.com/colmap/colmap
for v in 3.8 3.9 3.10 3.11 3.11.1 3.12.0; do
  echo "===== $v"
  cu=$(curl -sSL -m 40 "$P/$v/src/lib/SiftGPU/ProgramCU.cu" 2>/dev/null)
  if [ -z "$cu" ]; then
    cu=$(curl -sSL -m 40 "$P/$v/lib/SiftGPU/ProgramCU.cu" 2>/dev/null)
  fi
  if [ -z "$cu" ]; then echo "  (tag or path not found)"; continue; fi
  echo "  ProgramCU.cu bytes: ${#cu}"
  echo -n '  legacy texture<> refs: '; printf '%s' "$cu" | grep -c '^[[:space:]]*texture<'
  echo -n '  texture objects:       '; printf '%s' "$cu" | grep -c 'cudaTextureObject_t'
  cm=$(curl -sSL -m 40 "$P/$v/CMakeLists.txt" 2>/dev/null)
  echo -n '  ceres requirement:     '; printf '%s' "$cm" | grep -iE 'Ceres[^)]*[0-9]\.[0-9]' | head -2 | tr '\n' ' '; echo
  printf '%s' "$cm" | grep -iE 'find_package\(Ceres' | head -2 | sed 's/^/    /'
done
echo
echo '== installed ceres'
dpkg -s libceres-dev 2>/dev/null | grep -i version
