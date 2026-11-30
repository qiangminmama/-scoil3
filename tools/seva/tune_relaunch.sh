#!/bin/bash
# Make sure the matrix-2 queue is running (self-match-proof patterns) and report status.
cd /opt/wm/seva
old=$(pgrep -f "[t]une_matrix.sh /opt/wm/seva/tune-matrix-1.txt" | tr '\n' ' ')
if [ -n "$old" ]; then pkill -f "[t]une_matrix.sh /opt/wm/seva/tune-matrix-1.txt"; echo "stopped old queue loop: $old"; fi
if pgrep -f "[t]une_matrix.sh /opt/wm/seva/tune-matrix-2.txt" >/dev/null; then
  echo "matrix 2 loop running"
else
  nohup setsid bash /opt/wm/seva/tune_matrix.sh /opt/wm/seva/tune-matrix-2.txt > /opt/wm/seva/tune-matrix-2.out 2>&1 < /dev/null &
  sleep 1; echo "launched matrix 2"
fi
echo "== status $(date +%T)"
for r in tune-12f-40 tune-win10-40 tune-win10-60 tune-pad-40 tune-left-16; do
  if [ -f runs/$r/run.json ]; then echo "$r: DONE $(python3 -c "import json,sys;j=json.load(open(sys.argv[1]));print(j.get('frame_count'),'frames',j.get('window'),j.get('seconds'),'s')" runs/$r/run.json)"
  elif [ -f $r.log ]; then echo "$r: $(grep -qiE 'Traceback|CUDA out of memory' $r.log && echo ERROR || echo started)"; else echo "$r: not started"; fi
done
echo "== procs"; pgrep -af "[r]un_a2?.py --name|[t]une_matrix|[r]un_matrix" | sed -E 's#/opt/wm/venv/bin/python /opt/wm/seva/##; s#/root/spatialforge-rebuild/gpu.lock ##' | cut -c1-130
echo "== matrix-2 log"; cat tune-matrix-2.out 2>/dev/null | cut -c1-110
echo RELAUNCH_DONE
