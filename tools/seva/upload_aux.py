"""Resumable upload of SEVA auxiliary weights (SD2.1 VAE + CLIP ViT-H/14) to host A.

Each file is appended to <remote>.partial from the byte offset already present,
so a dropped SSH link only costs the in-flight chunk. The file is renamed after
the size matches. Credentials come from .env (SF_REMOTE_*).

Usage: python tools/seva/upload_aux.py
Log lines end with UPLOAD_AUX_DONE or UPLOAD_AUX_FAILED.
"""
import sys
import time
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT))

from dotenv import load_dotenv  # noqa: E402

load_dotenv(ROOT / ".env")

import paramiko  # noqa: E402

from app.remote import Remote  # noqa: E402

HUB = ROOT / ".runtime" / "seva" / "hf" / "hub"
CLIP = next(HUB.glob("models--laion--CLIP-ViT-H-14-laion2B-s32B-b79K/snapshots/*/open_clip_model.safetensors"))
VAE = next(HUB.glob("models--Manojb--stable-diffusion-2-1-base/snapshots/*/vae"))
DEST = "/opt/wm/weights/seva"
FILES = [
    (VAE / "config.json", f"{DEST}/sd21-vae/vae/config.json"),
    (VAE / "diffusion_pytorch_model.safetensors", f"{DEST}/sd21-vae/vae/diffusion_pytorch_model.safetensors"),
    (CLIP, f"{DEST}/clip/open_clip_model.safetensors"),
]
CHUNK = 1 << 20


def log(msg):
    print(time.strftime("%H:%M:%S"), msg, flush=True)


def rsize(sftp, path):
    try:
        return sftp.stat(path).st_size
    except IOError:
        return 0


def push(remote, local: Path, dst: str):
    size = local.stat().st_size
    part = dst + ".partial"
    for attempt in range(1, 40):
        try:
            sftp = paramiko.SFTPClient.from_transport(remote._ensure())
            if rsize(sftp, dst) == size:
                log(f"present {dst}")
                return
            off = rsize(sftp, part)
            if off > size:
                sftp.remove(part)
                off = 0
            log(f"attempt {attempt}: {dst} from {off}/{size}")
            t0, start = time.time(), off
            with open(local, "rb") as src, sftp.open(part, "ab") as out:
                out.set_pipelined(True)
                src.seek(off)
                while off < size:
                    buf = src.read(CHUNK)
                    out.write(buf)
                    off += len(buf)
                    if off % (256 * CHUNK) < CHUNK:
                        rate = (off - start) / max(time.time() - t0, 1e-3) / 1e6
                        log(f"  {off / 1e9:.2f}/{size / 1e9:.2f} GB  {rate:.1f} MB/s")
            if rsize(sftp, part) == size:
                sftp.posix_rename(part, dst)
                log(f"ok {dst}")
                return
        except Exception as exc:  # noqa: BLE001 - lossy link, resume from remote offset
            log(f"  link error: {type(exc).__name__}: {exc}")
            remote._drop()
            time.sleep(min(30, 3 * attempt))
    raise RuntimeError(f"giving up on {dst}")


def main():
    remote = Remote()
    remote.command(f"mkdir -p {DEST}/sd21-vae/vae {DEST}/clip")
    try:
        for local, dst in FILES:
            push(remote, local, dst)
    except Exception as exc:  # noqa: BLE001
        log(f"UPLOAD_AUX_FAILED: {exc}")
        sys.exit(1)
    log("UPLOAD_AUX_DONE")


if __name__ == "__main__":
    main()
