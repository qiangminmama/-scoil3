#!/usr/bin/env bash
# Install the 30-minute disk janitor as a systemd timer on host A. Idempotent.
set -euo pipefail
[ "$(id -u)" -eq 0 ] || { echo "run as root"; exit 1; }

S=/root/spatialforge-rebuild/disk_janitor.sh
[ -x "$S" ] || chmod +x "$S"

cat > /etc/systemd/system/scoil3-janitor.service <<'EOF'
[Unit]
Description=Scoil3 disk janitor (reclaim regenerable OpenMVS data and caches)
Documentation=file:///root/spatialforge-rebuild/disk_janitor.sh

[Service]
Type=oneshot
# Keep the A/B quality baseline job intact.
Environment=JANITOR_PROTECT=86bc00af296d45dea88d35119a15d47f
Environment=JANITOR_QUIET_MINUTES=45
Environment=JANITOR_KEEP_MESHES=3
ExecStart=/root/spatialforge-rebuild/disk_janitor.sh
# Never let cleanup compete with a reconstruction for CPU or IO.
Nice=19
IOSchedulingClass=idle
TimeoutStartSec=900
EOF

cat > /etc/systemd/system/scoil3-janitor.timer <<'EOF'
[Unit]
Description=Run the Scoil3 disk janitor every 30 minutes

[Timer]
OnBootSec=10min
OnUnitActiveSec=30min
AccuracySec=1min
Persistent=true

[Install]
WantedBy=timers.target
EOF

systemctl daemon-reload
systemctl enable --now scoil3-janitor.timer
echo '== timer state'
systemctl is-enabled scoil3-janitor.timer
systemctl list-timers scoil3-janitor.timer --no-pager
