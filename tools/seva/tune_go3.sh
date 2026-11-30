#!/bin/bash
cd /opt/wm/seva
if pgrep -f "[t]une_matrix.sh /opt/wm/seva/tune-matrix-3" >/dev/null; then echo "matrix 3 already running"; else
  nohup setsid bash /opt/wm/seva/tune_matrix.sh /opt/wm/seva/tune-matrix-3.txt > /opt/wm/seva/tune-matrix-3.out 2>&1 < /dev/null &
  sleep 1; echo "launched matrix 3"; fi
pgrep -af "[r]un_a2?.py --name|[r]un_a2?.py --image|[p]ipeline.sh /root|[t]une_matrix" | sed -E 's#/opt/wm/venv/bin/python /opt/wm/seva/##; s#/root/spatialforge-rebuild/gpu.lock ##; s#--image /opt/wm/seva/anchor-woman[^ ]* ##' | cut -c1-120
echo GO3_DONE
