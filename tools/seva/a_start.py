"""Upload a local script to A and start it detached with nohup.

Usage: python tools/seva/a_start.py <local_script.sh> <remote_path>
"""
import shlex
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT))

from dotenv import load_dotenv  # noqa: E402

load_dotenv(ROOT / ".env")

from app.remote import Remote  # noqa: E402

local, remote_path = sys.argv[1], sys.argv[2]
r = Remote()
r.check_available(timeout=20)
r.upload(local, remote_path)
q = shlex.quote(remote_path)
print(r.command(
    f"sed -i 's/\\r$//' {q} && chmod +x {q} && "
    f"(setsid nohup bash {q} >/dev/null 2>&1 < /dev/null &) && sleep 1 && echo started",
    timeout=60,
))
