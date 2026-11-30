#!/bin/bash
# Pause the tuning queue so reconstructions get the GPU next; the run in flight is left alone.
cd /opt/wm/seva
loop=$(pgrep -f "[t]une_matrix.sh" | tr '\n' ' ')
[ -n "$loop" ] && { kill $loop; echo "paused tuning loop: $loop"; }
waiters=$(pgrep -f "[f]lock -w 21600 .*run_a2?.py --name tune-" | tr '\n' ' ')
[ -n "$waiters" ] && { kill $waiters; echo "cancelled waiting tuning runs: $waiters"; }
sleep 1
echo "== still alive"; pgrep -af "[r]un_a2?.py --name|[t]une_matrix|[f]lock -w .*tune-" | sed -E 's#/opt/wm/venv/bin/python /opt/wm/seva/##; s#/root/spatialforge-rebuild/gpu.lock ##' | cut -c1-110
echo "== free MB on /"; df -m --output=avail / | tail -1
echo PAUSE_DONE
