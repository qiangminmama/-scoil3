#!/usr/bin/env python3
"""One-shot remote bootstrap over a single SSH exec channel, with retries.

The target link drops mid-transfer (SFTP aborts, auth takes ~15 s), so instead of
SFTP this streams the script as base64 through one exec channel and verifies the
byte count before starting it.  The whole "connect -> write -> start" sequence is
retried as a unit; nothing is left half-written because the file is replaced
atomically by the redirect.

  python tools/remote_bootstrap.py --host H --port P --user U --password PW \
      --script tools/weights_download.sh [--remote /root/x.sh] [--retries 12]
"""
import argparse
import base64
import os
import socket
import sys
import time

import paramiko


def connect(args):
    sock = socket.create_connection((args.host, args.port), timeout=30)
    sock.settimeout(45)
    t = paramiko.Transport(sock)
    t.banner_timeout = 45
    t.auth_timeout = 45
    t.connect(username=args.user, password=args.password)
    if not t.is_active():
        raise RuntimeError("transport inactive after auth")
    return t


def run(t, cmd, timeout=120, collect=True):
    chan = t.open_session()
    chan.settimeout(timeout)
    chan.exec_command(cmd)
    out = b""
    while True:
        try:
            chunk = chan.recv(65536)
        except socket.timeout:
            break
        if not chunk:
            break
        out += chunk
        if not collect and len(out) > 200:
            break
    chan.close()
    return out.decode("utf-8", "replace")


def attempt(args, payload_b64, remote_script, remote_log):
    t = connect(args)
    try:
        size = len(base64.b64decode(payload_b64))
        # chunked write keeps every single command short
        run(t, f"rm -f {remote_script}.b64 {remote_script}")
        step = 60000
        for i in range(0, len(payload_b64), step):
            chunk = payload_b64[i:i + step]
            run(t, f"printf '%s' '{chunk}' >> {remote_script}.b64")
        run(t, f"base64 -d {remote_script}.b64 > {remote_script} && rm -f {remote_script}.b64")
        got = run(t, f"stat -c %s {remote_script}").strip()
        if got != str(size):
            raise RuntimeError(f"size mismatch: {got} != {size}")
        run(t, f"chmod +x {remote_script}")
        out = run(t, f"nohup setsid bash {remote_script} > {remote_log} 2>&1 < /dev/null & echo STARTED $!",
                  collect=False)
        return out.strip()
    finally:
        t.close()


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--host", required=True)
    ap.add_argument("--port", type=int, default=22)
    ap.add_argument("--user", default="root")
    ap.add_argument("--password", required=True)
    ap.add_argument("--script", required=True)
    ap.add_argument("--remote", default=None)
    ap.add_argument("--log", default=None)
    ap.add_argument("--retries", type=int, default=12)
    args = ap.parse_args()

    remote_script = args.remote or f"/root/{os.path.basename(args.script)}"
    remote_log = args.log or os.path.splitext(remote_script)[0] + ".log"

    with open(args.script, "rb") as fh:
        payload = fh.read()
    payload_b64 = base64.b64encode(payload).decode("ascii")
    print(f"payload {len(payload)} bytes / {len(payload_b64)} b64 chars", flush=True)

    last = None
    for i in range(1, args.retries + 1):
        try:
            print(f"attempt {i}/{args.retries} ...", flush=True)
            started = attempt(args, payload_b64, remote_script, remote_log)
            print(f"remote: {started}")
            print(f"\nfollow with:\n  ssh -p {args.port} {args.user}@{args.host} 'tail -f {remote_log}'")
            return 0
        except Exception as exc:
            last = exc
            print(f"  failed: {type(exc).__name__}: {exc}", flush=True)
            time.sleep(min(45, 5 * i))
    raise SystemExit(f"giving up after {args.retries} attempts: {last}")


if __name__ == "__main__":
    sys.exit(main())
