#!/usr/bin/env bash
# Stop the benchmark run but keep what is expensive to recreate.
# colmap/database.db holds the extracted SIFT features (3.7 min of work);
# COLMAP reuses them on a later matching run, so the workspace stays.
WS=/root/spatialforge-rebuild/jobs/gpu-ab-1

for pat in 'pipeline.sh /root/spatialforge-rebuild/jobs/gpu-ab-1' 'exhaustive_matcher' 'feature_extractor'; do
  pkill -f "$pat" 2>/dev/null && echo "stopped: $pat"
done
sleep 3
pkill -9 -f 'jobs/gpu-ab-1' 2>/dev/null
sleep 1
echo '== still alive?'
pgrep -af 'gpu-ab-1|exhaustive_matcher|colmap' | grep -v pgrep || echo '  (clean)'
echo '== preserved'
ls -la "$WS/colmap/database.db" 2>/dev/null
du -sh "$WS" 2>/dev/null
echo '== load should fall back now'
uptime
nvidia-smi --query-gpu=memory.used,utilization.gpu --format=csv,noheader
df -h / | tail -1
