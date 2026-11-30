"""Download one Stable Virtual Camera run from GPU host A into data/seva-views/.

The host writes a nested tree under /opt/wm/seva/runs/<name>/; this flattens the
parts the web UI needs:

    data/seva-views/<name>/anchor.png        the image the trajectory started from
    data/seva-views/<name>/frame-NNN.png     generated views, in trajectory order
    data/seva-views/<name>/run.json          runtime/VRAM measured on the host

Credentials come from the process environment or .env (SF_REMOTE_*), never from
arguments, so they stay out of the shell history and logs.

Usage:
    python tools/seva/fetch_run.py --name cat24
"""

from __future__ import annotations

import argparse
import json
import os
import posixpath
import socket
import sys
import time
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
REMOTE_RUNS = "/opt/wm/seva/runs"
# Final (second-pass) frames. first-pass/samples-rgb is the coarse pass.
FRAMES_SUBDIR = "out/img2trajvid_s-prob/scene/samples-rgb"
INPUT_FRAME = "out/img2trajvid_s-prob/scene/input/000.png"


def load_env() -> None:
    env = ROOT / ".env"
    if not env.is_file():
        return
    for line in env.read_text(encoding="utf-8").splitlines():
        line = line.strip()
        if not line or line.startswith("#") or "=" not in line:
            continue
        key, value = line.split("=", 1)
        os.environ.setdefault(key.strip(), value.strip().strip("'").strip('"'))


def connect(attempts: int = 5):
    import paramiko

    host = os.environ.get("SF_REMOTE_HOST", "ip.fz8.suanlix.cn")
    port = int(os.environ.get("SF_REMOTE_PORT", "17348"))
    user = os.environ.get("SF_REMOTE_USER", "root")
    password = os.environ.get("SF_REMOTE_PASSWORD", "")
    if not password:
        sys.exit("SF_REMOTE_PASSWORD is not set; cannot reach the GPU host.")
    last: Exception | None = None
    for attempt in range(1, attempts + 1):
        try:
            sock = socket.create_connection((host, port), timeout=25)
            sock.settimeout(300)
            transport = paramiko.Transport(sock)
            transport.banner_timeout = 60
            transport.auth_timeout = 60
            transport.connect(username=user, password=password)
            return transport
        except Exception as exc:  # noqa: BLE001 - transient link failures are common here
            last = exc
            time.sleep(min(10, 2 * attempt))
    sys.exit(f"SSH connect failed after {attempts} attempts: {last}")


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--name", required=True, help="run name on the GPU host")
    parser.add_argument("--anchor", help="local anchor image to copy in as anchor.png")
    parser.add_argument("--passes", action="store_true",
                        help="also fetch first-pass/ and second-pass/ diagnostics (needs --save_pass_diagnostics)")
    args = parser.parse_args()

    load_env()
    out_dir = ROOT / "data" / "seva-views" / args.name
    out_dir.mkdir(parents=True, exist_ok=True)

    import paramiko

    def fetch_tree(sftp, remote_dir, local_dir, depth=0):
        """Copy every PNG below remote_dir, keeping the relative layout."""
        try:
            entries = sftp.listdir_attr(remote_dir)
        except FileNotFoundError:
            return 0
        count = 0
        for entry in entries:
            remote = posixpath.join(remote_dir, entry.filename)
            if entry.longname.startswith("d") and depth < 3:
                count += fetch_tree(sftp, remote, local_dir / entry.filename, depth + 1)
            elif entry.filename.endswith(".png"):
                local_dir.mkdir(parents=True, exist_ok=True)
                sftp.get(remote, str(local_dir / entry.filename))
                count += 1
        return count

    transport = connect()
    try:
        sftp = paramiko.SFTPClient.from_transport(transport)
        remote_run = posixpath.join(REMOTE_RUNS, args.name)
        frames_dir = posixpath.join(remote_run, FRAMES_SUBDIR)
        try:
            names = sorted(n for n in sftp.listdir(frames_dir) if n.endswith(".png"))
        except FileNotFoundError:
            sys.exit(f"No final frames on the host yet: {frames_dir}")
        if not names:
            sys.exit(f"No PNG frames in {frames_dir}")

        for name in names:
            index = int(Path(name).stem)
            local = out_dir / f"frame-{index:03d}.png"
            sftp.get(posixpath.join(frames_dir, name), str(local))
            print(f"frame {index:03d} -> {local.name} ({local.stat().st_size} B)", flush=True)

        # The anchor: prefer the original full-resolution image when given,
        # otherwise the downscaled frame the model actually conditioned on.
        anchor = out_dir / "anchor.png"
        if args.anchor:
            anchor.write_bytes(Path(args.anchor).read_bytes())
        else:
            try:
                sftp.get(posixpath.join(remote_run, INPUT_FRAME), str(anchor))
            except FileNotFoundError:
                print("warning: no anchor frame found on the host", flush=True)

        run_meta = out_dir / "run.json"
        try:
            sftp.get(posixpath.join(remote_run, "run.json"), str(run_meta))
        except FileNotFoundError:
            print("warning: run.json missing (run may still be in progress)", flush=True)
        if args.passes:
            scene = posixpath.join(remote_run, "out/img2trajvid_s-prob/scene")
            for sub in ("first-pass", "second-pass"):
                got = fetch_tree(sftp, posixpath.join(scene, sub), out_dir / sub)
                print(f"{sub}: {got} PNGs", flush=True)
        sftp.close()
    finally:
        transport.close()

    report = {
        "run": args.name,
        "frames": len(sorted(out_dir.glob("frame-*.png"))),
        "anchor": (out_dir / "anchor.png").is_file(),
        "dir": str(out_dir),
    }
    print(json.dumps(report, indent=2))


if __name__ == "__main__":
    main()
