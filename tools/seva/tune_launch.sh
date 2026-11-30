#!/bin/bash
# Start the tuning matrix detached on host A and report the GPU queue.
cd /opt/wm/seva || exit 1
if pgrep -af "tune_matrix.sh" | grep -v pgrep >/dev/null; then
  echo "tune_matrix.sh already running:"; pgrep -af "tune_matrix.sh" | grep -v pgrep
else
  nohup setsid bash /opt/wm/seva/tune_matrix.sh /opt/wm/seva/tune-matrix-1.txt > /opt/wm/seva/tune-matrix-1.out 2>&1 < /dev/null &
  sleep 1
  echo "launched"
fi
echo "== queue"; pgrep -af 'run_a2?.py|run_matrix|tune_matrix' | grep -v pgrep | sed -E 's#/opt/wm/venv/bin/python ##; s#/root/spatialforge-rebuild/gpu.lock ##' | cut -c1-150
echo "== disk"; df -h / | tail -1
echo "== matrix"; cat /opt/wm/seva/tune-matrix-1.txt
echo LAUNCH_DONE
