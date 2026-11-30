"""Check from this machine whether HF_TOKEN can read the gated SEVA weights.

Prints only status codes and the account name, never the token.
"""
import os
from pathlib import Path

import httpx
from dotenv import load_dotenv

load_dotenv(Path(__file__).resolve().parents[2] / ".env")
token = os.environ["HF_TOKEN"].strip()
headers = {"Authorization": f"Bearer {token}"}
repo = "stabilityai/stable-virtual-camera"
for base in ("https://huggingface.co", "https://hf-mirror.com"):
    try:
        with httpx.Client(timeout=25, follow_redirects=False, headers=headers) as client:
            who = client.get(f"{base}/api/whoami-v2")
            name = who.json().get("name") if who.status_code == 200 else None
            head = client.head(f"{base}/{repo}/resolve/main/modelv1.1.safetensors")
            detail = head.headers.get("x-error-message") or head.headers.get("x-error-code") or ""
            print(f"{base}: whoami={who.status_code} user={name} weights={head.status_code} {detail}")
    except httpx.HTTPError as exc:
        print(f"{base}: {type(exc).__name__} {exc}")
