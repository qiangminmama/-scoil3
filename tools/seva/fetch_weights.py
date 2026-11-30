"""Download SEVA v1.1 weights to this machine, then upload them to host A.

Both phases resume after interruption: the local download uses HTTP Range on a
.partial file, and the upload appends to the remote .partial file from its
current size. Progress goes to out/seva/fetch.log.

Usage: python -u tools/seva/fetch_weights.py
"""
import hashlib
import os
import sys
import time
from pathlib import Path

import httpx
import paramiko
from dotenv import load_dotenv

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT))
load_dotenv(ROOT / ".env")

from app.remote import Remote  # noqa: E402

NAME = "modelv1.1.safetensors"
SIZE = 5_056_009_640
URL = f"https://hf-mirror.com/stabilityai/stable-virtual-camera/resolve/main/{NAME}"
LOCAL = ROOT / ".runtime" / "seva" / NAME  # .runtime/ is git-ignored
REMOTE = f"/opt/wm/weights/seva/{NAME}"
LOG = ROOT / ".runtime" / "seva" / "fetch.log"


def log(msg: str) -> None:
    line = f"{time.strftime('%H:%M:%S')} {msg}"
    print(line, flush=True)
    with LOG.open("a", encoding="utf-8") as handle:
        handle.write(line + "\n")


def progress(label: str, done: int, start_bytes: int, start_time: float) -> str:
    speed = (done - start_bytes) / max(time.time() - start_time, 1e-6)
    eta = (SIZE - done) / speed / 60 if speed > 0 else float("inf")
    return f"{label} {done/1e9:.2f}/{SIZE/1e9:.2f} GB ({done*100/SIZE:.1f}%) {speed/1e6:.2f} MB/s ETA {eta:.0f} min"


def download() -> None:
    partial = LOCAL.with_suffix(".partial")
    if LOCAL.is_file() and LOCAL.stat().st_size == SIZE:
        log("local file already complete")
        return
    token = os.environ["HF_TOKEN"].strip()
    for attempt in range(1, 200):
        have = partial.stat().st_size if partial.exists() else 0
        if have == SIZE:
            break
        try:
            with httpx.Client(timeout=httpx.Timeout(60, connect=20), follow_redirects=False) as client:
                # Follow redirects by hand: hf-mirror -> huggingface.co (needs the
                # token) -> signed CDN URL (must NOT get the token).
                target, cdn = URL, None
                for _ in range(6):
                    host = httpx.URL(target).host
                    hdr = {"Range": "bytes=0-0"}
                    if host.endswith(("hf-mirror.com", "huggingface.co")):
                        hdr["Authorization"] = f"Bearer {token}"
                    hop = client.get(target, headers=hdr)
                    hop.close()
                    if hop.is_redirect:
                        target = str(httpx.URL(target).join(hop.headers["location"]))
                        continue
                    if hop.status_code in (200, 206):
                        cdn = target
                    break
                if not cdn:
                    raise httpx.HTTPError(f"cannot resolve CDN URL (last HTTP {hop.status_code})")
                with client.stream("GET", cdn, headers={"Range": f"bytes={have}-"}) as resp:
                    if resp.status_code not in (200, 206):
                        raise httpx.HTTPError(f"HTTP {resp.status_code}")
                    if resp.status_code == 200 and have:
                        have = 0  # server ignored Range; restart cleanly
                        partial.unlink(missing_ok=True)
                    t0, b0, last = time.time(), have, 0.0
                    with partial.open("ab") as handle:
                        for chunk in resp.iter_bytes(1 << 20):
                            handle.write(chunk)
                            have += len(chunk)
                            if time.time() - last > 30:
                                log(progress("download", have, b0, t0))
                                last = time.time()
        except (httpx.HTTPError, OSError) as exc:
            log(f"download attempt {attempt} interrupted at {have/1e9:.2f} GB: {type(exc).__name__} {exc}")
            time.sleep(min(30, 3 * attempt))
    if partial.stat().st_size != SIZE:
        raise SystemExit("download incomplete")
    partial.replace(LOCAL)
    log("download complete")


def sha256_local() -> str:
    digest = hashlib.sha256()
    with LOCAL.open("rb") as handle:
        for block in iter(lambda: handle.read(1 << 22), b""):
            digest.update(block)
    return digest.hexdigest()


def upload() -> None:
    remote = Remote()
    # Stop the slow on-host download first so it cannot write the same path.
    for attempt in range(1, 30):
        try:
            remote.command(
                "for p in $(pgrep -f /opt/wm/seva_setup.sh) $(pgrep -f 'curl.*modelv1.1.safetensors'); do "
                "[ \"$p\" = \"$$\" ] || kill \"$p\" 2>/dev/null; done; "
                f"sleep 1; rm -f {REMOTE}; mkdir -p /opt/wm/weights/seva",
                timeout=60,
            )
            break
        except Exception as exc:  # noqa: BLE001 - lossy link
            log(f"prepare attempt {attempt} failed: {type(exc).__name__} {exc}")
            remote._drop()
            time.sleep(min(30, 3 * attempt))
    partial = REMOTE + ".partial"
    for attempt in range(1, 200):
        try:
            sftp = paramiko.SFTPClient.from_transport(remote._ensure())
            # A stalled link otherwise blocks a write forever; time out and resume.
            sftp.get_channel().settimeout(90)
            try:
                try:
                    if sftp.stat(REMOTE).st_size == SIZE:
                        log("remote file already complete")
                        return
                except FileNotFoundError:
                    pass
                try:
                    have = sftp.stat(partial).st_size
                except FileNotFoundError:
                    have = 0
                t0, b0, last = time.time(), have, 0.0
                with LOCAL.open("rb") as src, sftp.open(partial, "ab") as dst:
                    dst.set_pipelined(True)
                    src.seek(have)
                    for block in iter(lambda: src.read(1 << 20), b""):
                        dst.write(block)
                        have += len(block)
                        if time.time() - last > 30:
                            log(progress("upload", have, b0, t0))
                            last = time.time()
                if sftp.stat(partial).st_size == SIZE:
                    sftp.rename(partial, REMOTE)
                    log("upload complete")
                    return
            finally:
                sftp.close()
        except Exception as exc:  # noqa: BLE001 - lossy link, resume from remote size
            log(f"upload attempt {attempt} interrupted: {type(exc).__name__} {exc}")
            remote._drop()
            time.sleep(min(30, 3 * attempt))
    raise SystemExit("upload failed")


def verify(expected: str) -> None:
    remote = Remote()
    out = remote.command(f"sha256sum {REMOTE}", timeout=600).split()[0]
    log(f"sha256 local={expected[:16]} remote={out[:16]} match={out == expected}")
    if out != expected:
        raise SystemExit("checksum mismatch")


if __name__ == "__main__":
    LOCAL.parent.mkdir(parents=True, exist_ok=True)
    download()
    digest = sha256_local()
    log(f"local sha256 {digest[:16]}")
    upload()
    verify(digest)
    log("FETCH_WEIGHTS_DONE")
