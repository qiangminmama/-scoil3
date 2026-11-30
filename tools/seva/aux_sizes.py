"""List sizes of SEVA's auxiliary model files on hf-mirror (no token printed)."""
import os
from pathlib import Path

import httpx
from dotenv import load_dotenv

load_dotenv(Path(__file__).resolve().parents[2] / ".env")
auth = {"Authorization": f"Bearer {os.environ['HF_TOKEN'].strip()}"}
for repo in ("laion/CLIP-ViT-H-14-laion2B-s32B-b79K",
             "stabilityai/stable-diffusion-2-1-base",
             "Manojb/stable-diffusion-2-1-base"):
    try:
        r = httpx.get(f"https://hf-mirror.com/api/models/{repo}/tree/main?recursive=1",
                      headers=auth, timeout=30)
        if r.status_code != 200:
            print(repo, "HTTP", r.status_code)
            continue
        for f in r.json():
            if f.get("type") == "file" and (f["path"].startswith(("vae/", "open_clip")) or f.get("size", 0) > 1e9 or f["path"].endswith(".json")):
                print(f"{repo}  {f['path']}  {f.get('size', 0)/1e6:.1f} MB")
    except httpx.HTTPError as exc:
        print(repo, type(exc).__name__, exc)
