"""Pack the SEVA Python sources on A (no assets/benchmark) and pull them here."""
import sys
import tarfile
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT))

from dotenv import load_dotenv  # noqa: E402

load_dotenv(ROOT / ".env")

import paramiko  # noqa: E402

from app.remote import Remote  # noqa: E402

dest = ROOT / ".runtime" / "seva" / "src" / "stable-virtual-camera"
archive = ROOT / ".runtime" / "seva" / "seva-py.tar.gz"
remote = Remote()
print(remote.command(
    "cd /opt/wm/src/stable-virtual-camera && "
    "tar --exclude='*.mp4' --exclude='*.png' --exclude='*.jpg' -czf /tmp/seva-py.tar.gz "
    "seva demo.py pyproject.toml LICENSE third_party/dust3r && ls -la /tmp/seva-py.tar.gz",
    timeout=120,
))
sftp = paramiko.SFTPClient.from_transport(remote._ensure())
sftp.get_channel().settimeout(90)
sftp.get("/tmp/seva-py.tar.gz", str(archive))
sftp.close()
dest.mkdir(parents=True, exist_ok=True)
with tarfile.open(archive) as bundle:
    bundle.extractall(dest, filter="data")
print("extracted to", dest, sorted(p.name for p in dest.iterdir()))
