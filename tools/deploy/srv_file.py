"""Two-way file transfer with the production host (paramiko, password from .env).

Usage:
  python tools/deploy/srv_file.py get <remote> <local>
  python tools/deploy/srv_file.py put <local> <remote>
  python tools/deploy/srv_file.py run "<remote command>"
"""
from __future__ import annotations

import os
import sys

import paramiko

# Remote output is UTF-8; the Windows console defaults to GBK, which raises on
# characters it cannot map. Never let encoding decide whether a command ran.
for stream in (sys.stdout, sys.stderr):
    try:
        stream.reconfigure(encoding="utf-8", errors="replace")
    except (AttributeError, ValueError):
        pass

ROOT = r"D:\AI\SpatialForge-Rebuild"


def credentials() -> dict:
    cfg = {}
    with open(os.path.join(ROOT, ".env"), encoding="utf-8") as fh:
        for line in fh:
            line = line.strip()
            if "=" not in line or line.startswith("#"):
                continue
            key, val = line.split("=", 1)
            cfg[key.strip()] = val.strip().strip("'\"")
    return cfg


def connect() -> paramiko.SSHClient:
    cfg = credentials()
    client = paramiko.SSHClient()
    client.set_missing_host_key_policy(paramiko.AutoAddPolicy())
    client.connect("47.238.180.93", username=cfg.get("SF_REMOTE_USER", "root"),
                   password=cfg["SF_REMOTE_PASSWORD"], timeout=20,
                   look_for_keys=False, allow_agent=False)
    return client


def main() -> int:
    if len(sys.argv) < 3:
        print(__doc__)
        return 2
    action = sys.argv[1]
    client = connect()
    try:
        if action == "run":
            _, out, err = client.exec_command(" ".join(sys.argv[2:]), timeout=900)
            sys.stdout.write(out.read().decode(errors="replace"))
            errtext = err.read().decode(errors="replace")
            if errtext.strip():
                sys.stdout.write("[stderr] " + errtext)
            return out.channel.recv_exit_status()
        if action in ("get", "put"):
            remote, local = (sys.argv[2], sys.argv[3]) if action == "get" \
                else (sys.argv[3], sys.argv[2])
            sftp = client.open_sftp()
            try:
                if action == "get":
                    sftp.get(remote, local)
                    print(f"got {remote} -> {local}")
                else:
                    sftp.put(local, remote)
                    print(f"put {local} -> {remote}")
            finally:
                sftp.close()
            return 0
        print(f"unknown action {action}")
        return 2
    finally:
        client.close()


if __name__ == "__main__":
    sys.exit(main())
