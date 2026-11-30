NAME=${NAME:-t1-dragon}
date +%T
pgrep -af run_a.py | grep -v pgrep || echo "(no run_a.py process)"
nvidia-smi --query-gpu=memory.used,utilization.gpu --format=csv,noheader
tr '\r' '\n' < /opt/wm/seva/runs/$NAME.log | grep -v -iE 'warn|^\s*$' | tail -n 25
