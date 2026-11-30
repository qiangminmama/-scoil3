WS=/root/spatialforge-rebuild/jobs/gpu-ab-1
date +%T
echo "== alive:"; pgrep -af 'pipeline.sh|DensifyPointCloud|ReconstructMesh|RefineMesh|TextureMesh|colmap' | grep -v pgrep | head -5 || echo '  (none)'
echo "== progress:"; cat "$WS/progress.json" 2>/dev/null; echo
echo "== timings so far:"; cat "$WS/timings.jsonl" 2>/dev/null
echo "== config:"; cat "$WS/pipeline-config.json" 2>/dev/null
echo "== which binaries:"; grep -m1 'toolchain:' "$WS/inference.log" 2>/dev/null
echo "== GPU:"; nvidia-smi --query-gpu=memory.used,utilization.gpu --format=csv,noheader
echo "== warnings:"; cat "$WS/warnings.txt" 2>/dev/null
echo "== launcher:"; tail -5 "$WS/launcher.log" 2>/dev/null
echo "== log tail:"; tr '\r' '\n' < "$WS/inference.log" 2>/dev/null | grep -vE '^\s*$' | tail -12
echo "== disk:"; df -h / | tail -1
echo "== result:"; cat "$WS/result.json" 2>/dev/null
exit 0
