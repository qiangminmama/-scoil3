# Start one detached SEVA run on A. Edit NAME/IMG/NT before pushing.
NAME=${NAME:-t1-dragon}
IMG=${IMG:-/opt/wm/src/stable-virtual-camera/assets/basic/lily-dragon.png}
NT=${NT:-20}
mkdir -p /opt/wm/seva/runs
LOG=/opt/wm/seva/runs/$NAME.log
cd /opt/wm/seva
nohup setsid /opt/wm/venv/bin/python run_a.py --image "$IMG" --name "$NAME" --num_targets "$NT" >"$LOG" 2>&1 < /dev/null &
sleep 2
echo "started pid $! log $LOG"
