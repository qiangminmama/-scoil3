"""Copy HF_TOKEN from local .env to A as ~/.cache/huggingface/token (mode 600).

The token is written over SFTP, never placed on a command line or in logs.
"""
import os
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT))

from dotenv import load_dotenv  # noqa: E402

load_dotenv(ROOT / ".env")

import paramiko  # noqa: E402

from app.remote import Remote  # noqa: E402

token = os.environ.get("HF_TOKEN", "").strip()
if not token.startswith("hf_"):
    sys.exit("HF_TOKEN missing in .env")
remote = Remote()
remote.command("mkdir -p /root/.cache/huggingface && chmod 700 /root/.cache/huggingface")
sftp = paramiko.SFTPClient.from_transport(remote._ensure())
with sftp.open("/root/.cache/huggingface/token", "w") as handle:
    handle.write(token)
sftp.chmod("/root/.cache/huggingface/token", 0o600)
sftp.close()
# Verify access to the gated repo without printing the token.
print(remote.command(
    "T=$(cat /root/.cache/huggingface/token); "
    "for u in https://huggingface.co https://hf-mirror.com; do "
    "printf '%s whoami: ' $u; timeout 20 curl -s -o /dev/null -w '%{http_code}' -H \"Authorization: Bearer $T\" $u/api/whoami-v2; "
    "printf '  gated file: '; timeout 20 curl -s -o /dev/null -w '%{http_code}\\n' -r 0-99 -L -H \"Authorization: Bearer $T\" "
    "$u/stabilityai/stable-virtual-camera/resolve/main/modelv1.1.safetensors; done",
    timeout=90,
))
