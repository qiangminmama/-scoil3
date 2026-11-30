# Read-only: did each stage actually use the GPU, and where did its time go?
J=/root/spatialforge-rebuild/jobs/86bc00af296d45dea88d35119a15d47f
echo "== job $J (76 images, the one with full timings)"

for s in densify reconstruct refine texture; do
  echo
  echo "===== $s.log"
  L=$J/mvs/$s.log
  [ -f "$L" ] || { echo "(missing)"; continue; }
  stat -c '  %s bytes' "$L"
  echo '  -- CUDA / device lines:'
  tr '\r' '\n' < "$L" | grep -iE 'cuda|gpu|device|nvrtc|fallback|cpu processing' | sort -u | head -12 | sed 's/^/    /'
  echo '  -- phase timings (lines ending in a duration):'
  tr '\r' '\n' < "$L" | grep -oE '^[A-Z][^.]*(completed|performed|initialized|loaded|saved|estimated|selected|generated)[^(]*\([0-9][^)]*\)' \
    | sed 's/^/    /' | head -25
  echo '  -- any warning/error:'
  tr '\r' '\n' < "$L" | grep -iE 'warn|error|fail' | sort -u | head -6 | sed 's/^/    /'
done

echo
echo '== does RefineMesh link NVRTC (runtime kernel compilation)?'
ldd /usr/local/bin/RefineMesh | grep -iE 'nvrtc|cuda' || echo '(none)'
echo '== does the v21 source use KernelRT/NVRTC for refine?'
grep -nE 'KernelRT|nvrtc|__device__|__global__' /opt/wm/src/openMVS_v21/libs/MVS/SceneRefineCUDA.cpp 2>/dev/null | head -8
echo '== is --cuda-finalize present in this build?'
timeout 20 /usr/local/bin/RefineMesh --help 2>&1 | grep -i 'finalize' || echo '(not advertised)'
