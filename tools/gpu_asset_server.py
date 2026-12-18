"""Read-only asset server for generated job files, with signed URLs.

Runs on the GPU host so browsers can pull large GLBs straight from it instead
of going through the Hong Kong server. URLs are signed by the backend with the
shared SF_ASSET_SECRET and expire; only a whitelist of artifact names is
served, and only from a job directory.

    GET /f/<job>/<name>?exp=<unix>&sig=<hex>

Run:  SF_ASSET_SECRET=... python3 gpu_asset_server.py [--port 18080]
"""

from __future__ import annotations

import argparse
import asyncio
import hashlib
import hmac
import os
import re
import time
from pathlib import Path

from aiohttp import web

JOBS_ROOT = Path(os.environ.get("SF_JOBS_ROOT", "/root/spatialforge-rebuild/jobs"))
ALLOWED = {
    "mesh.glb",
    "preview.glb",
    "lod1.glb",
    "mesh-projected.glb",
    "mesh-projected-lod1.glb",
    "mesh-projected-preview.glb",
    "mesh.png",
    "thumb.png",
    "rigged.glb",
    "inference.log",
}
JOB_ID = re.compile(r"^[0-9a-f]{32}$")


def signature(secret: str, job: str, name: str, expires: int) -> str:
    payload = f"{job}/{name}:{expires}".encode()
    return hmac.new(secret.encode(), payload, hashlib.sha256).hexdigest()[:32]


def locate(job: str, name: str) -> Path | None:
    root = JOBS_ROOT / job
    for candidate in (root / "mvs" / name, root / "output" / "0" / name, root / name):
        if candidate.is_file():
            return candidate
    return None


def make_app(secret: str) -> web.Application:
    app = web.Application()

    async def asset(request: web.Request) -> web.StreamResponse:
        job = request.match_info["job"]
        name = request.match_info["name"]
        if not JOB_ID.fullmatch(job) or name not in ALLOWED:
            raise web.HTTPNotFound()
        try:
            expires = int(request.query.get("exp", "0"))
        except ValueError:
            raise web.HTTPForbidden() from None
        if expires < time.time():
            raise web.HTTPForbidden(text="link expired")
        if not hmac.compare_digest(signature(secret, job, name, expires),
                                   request.query.get("sig", "")):
            raise web.HTTPForbidden(text="bad signature")
        path = locate(job, name)
        if path is None:
            raise web.HTTPNotFound()
        response = web.FileResponse(path, headers={
            "Cache-Control": "private, no-cache",
            "Access-Control-Allow-Origin": "*",
            "Access-Control-Expose-Headers": "Content-Length, Content-Range",
        })
        return response

    async def health(_: web.Request) -> web.Response:
        return web.json_response({"status": "ok"})

    async def preflight(_: web.Request) -> web.Response:
        return web.Response(headers={
            "Access-Control-Allow-Origin": "*",
            "Access-Control-Allow-Methods": "GET, OPTIONS",
            "Access-Control-Allow-Headers": "Range",
            "Access-Control-Max-Age": "600",
        })

    app.router.add_get("/health", health)
    app.router.add_get("/f/{job}/{name}", asset)
    app.router.add_options("/f/{job}/{name}", preflight)
    return app


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--port", type=int, default=int(os.environ.get("SF_ASSET_PORT", "18080")))
    args = parser.parse_args()
    secret = os.environ.get("SF_ASSET_SECRET", "").strip()
    if len(secret) < 16:
        raise SystemExit("SF_ASSET_SECRET is missing or too short")
    web.run_app(make_app(secret), host="0.0.0.0", port=args.port, print=None)


if __name__ == "__main__":
    main()
