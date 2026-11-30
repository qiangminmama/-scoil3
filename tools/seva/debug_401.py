"""Find which hop returns 401 (prints status codes and hosts only, never the token)."""
import os
from pathlib import Path

import httpx
from dotenv import load_dotenv

load_dotenv(Path(__file__).resolve().parents[2] / ".env")
token = os.environ["HF_TOKEN"].strip()
url = "https://hf-mirror.com/stabilityai/stable-virtual-camera/resolve/main/modelv1.1.safetensors"
auth = {"Authorization": f"Bearer {token}"}
with httpx.Client(timeout=30, follow_redirects=False) as c:
    for rng in ("bytes=0-0", "bytes=0-", None):
        h = dict(auth)
        if rng:
            h["Range"] = rng
        r = c.get(url, headers=h)
        loc = r.headers.get("location", "")
        print(f"mirror range={rng}: {r.status_code} -> {httpx.URL(loc).host if loc else '-'}")
        r.close()
        if loc:
            for with_auth in (False, True):
                hh = {"Range": "bytes=0-1023"}
                if with_auth:
                    hh.update(auth)
                with c.stream("GET", loc, headers=hh) as s:
                    print(f"   cdn with_auth={with_auth}: {s.status_code}")
            break
