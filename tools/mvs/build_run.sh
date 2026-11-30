#!/usr/bin/env bash
# Build the isolated CUDA OpenMVS tree, detached so an SSH drop cannot kill it.
# Progress: /opt/mvs-cuda/build.log ; final marker MVS_BUILD_OK / MVS_BUILD_FAILED
BUILD=/opt/mvs-cuda/build
LOG=/opt/mvs-cuda/build.log

# Keep the janitor off this tree while it is being worked on.
mkdir -p /etc/systemd/system/scoil3-janitor.service.d
cat > /etc/systemd/system/scoil3-janitor.service.d/override.conf <<'EOF'
[Service]
Environment=JANITOR_BUILD_PROTECT=/opt/mvs-cuda/build
EOF
systemctl daemon-reload

start() {
  : > "$LOG"
  nohup setsid bash -c '
    BUILD=/opt/mvs-cuda/build
    # 8 cores; leave one for the SSH polling we do while this runs.
    if cmake --build "$BUILD" --parallel 7 2>&1; then
      echo MVS_BUILD_OK
    else
      echo MVS_BUILD_FAILED
    fi
    ls -la "$BUILD/bin" 2>/dev/null
    df -h / | tail -1
  ' >> "$LOG" 2>&1 < /dev/null &
  sleep 2
  echo "build started, log $LOG"
}

case "${1:-start}" in
  start) start ;;
  status)
    echo "== running compilers: $(pgrep -c -x 'cc1plus|cicc|nvcc' 2>/dev/null || echo 0)"
    grep -cE '^\[' "$LOG" 2>/dev/null | sed 's/^/progress lines: /'
    tail -n "${2:-25}" "$LOG"
    grep -qE 'MVS_BUILD_(OK|FAILED)' "$LOG" && echo "--- finished ---"
    df -h / | tail -1 ;;
esac
