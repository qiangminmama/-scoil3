"""Measure how fast THIS machine can pull the SEVA weights (20 s sample)."""
import os
import time
from pathlib import Path

import httpx
from dotenv import load_dotenv

load_dotenv(Path(__file__).resolve().parents[2] / ".env")
headers = {"Authorization": f"Bearer {os.environ['HF_TOKEN'].strip()}"}
url = "https://hf-mirror.com/stabilityai/stable-virtual-camera/resolve/main/modelv1.1.safetensors"
try:
    with httpx.Client(timeout=30, follow_redirects=True, headers=headers) as client:
        start, got = time.time(), 0
        with client.stream("GET", url, headers={"Range": "bytes=0-300000000"}) as resp:
            print("status", resp.status_code, "host", resp.url.host)
            for chunk in resp.iter_bytes(1 << 16):
                got += len(chunk)
                if time.time() - start > 20:
                    break
        secs = time.time() - start
        print(f"local: {got/1e6:.1f} MB in {secs:.0f}s = {got/secs/1e6:.2f} MB/s")
except httpx.HTTPError as exc:
    print("local fail:", type(exc).__name__, exc)
