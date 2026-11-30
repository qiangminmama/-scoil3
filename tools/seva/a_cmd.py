"""Run one shell snippet (read from a local file) on GPU host A and print the output.

Usage: python tools/seva/a_cmd.py <script.sh> [timeout_seconds]
"""
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT))

from dotenv import load_dotenv  # noqa: E402

load_dotenv(ROOT / ".env")

from app.remote import Remote, RemoteError  # noqa: E402

script = Path(sys.argv[1]).read_text(encoding="utf-8")
timeout = int(sys.argv[2]) if len(sys.argv) > 2 else 300
try:
    remote = Remote()
    remote.check_available(timeout=20)
    print(remote.command(f"bash -c {__import__('shlex').quote(script)}", timeout=timeout, attempts=1), flush=True)
except RemoteError as exc:
    print("REMOTE_ERROR:", exc)
    sys.exit(2)
