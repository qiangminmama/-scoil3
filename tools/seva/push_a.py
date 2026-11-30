"""Upload small local files to host A. Usage: python tools/seva/push_a.py <local> <remote> [<local> <remote> ...]"""
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT))
from dotenv import load_dotenv  # noqa: E402

load_dotenv(ROOT / ".env")
from app.remote import Remote  # noqa: E402

r = Remote()
pairs = sys.argv[1:]
for local, remote in zip(pairs[::2], pairs[1::2]):
    r.command(f"mkdir -p $(dirname {remote})")
    r.upload(local, remote)
    print("pushed", local, "->", remote, r.file_size(remote), "bytes")
