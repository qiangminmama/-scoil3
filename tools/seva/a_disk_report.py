"""Read-only disk usage report for GPU host A. Deletes nothing."""
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT))

from dotenv import load_dotenv  # noqa: E402

load_dotenv(ROOT / ".env")

from app.remote import Remote, RemoteError  # noqa: E402

PROBE = r"""
echo '== top level'; timeout 90 du -xsh /usr /var /opt /root /home /tmp /swapfile 2>/dev/null | sort -rh
echo '== spatialforge jobs (largest 25)'; timeout 90 du -xsh /root/spatialforge-rebuild/jobs/* 2>/dev/null | sort -rh | head -25
echo '== job count'; ls /root/spatialforge-rebuild/jobs 2>/dev/null | wc -l
echo '== other spatialforge'; timeout 60 du -xsh /root/spatialforge-rebuild/* 2>/dev/null | sort -rh | head -10
echo '== caches'; timeout 60 du -xsh /root/.cache/* /root/.conda /root/miniforge3 /var/cache/apt /var/log 2>/dev/null | sort -rh | head -15
echo '== running pipelines'; pgrep -af 'pipeline.sh|DensifyPointCloud|colmap|python' | head
echo DISK_DONE
"""

try:
    remote = Remote()
    remote.check_available(timeout=20)
    print(remote.command(PROBE, timeout=300, attempts=1), flush=True)
except RemoteError as exc:
    print("REMOTE_ERROR:", exc)
    sys.exit(2)
