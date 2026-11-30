"""Local (self-hosted) world assets.

These are reconstructions produced by our own GPU pipeline (DUSt3R / gsplat),
not by a closed-source provider.  Each world is a directory under
``data/local-worlds/<id>/`` holding ``world.json`` plus the splat/export files.
"""

from __future__ import annotations

import json
import os
import re
import subprocess
import sys
from pathlib import Path
from uuid import uuid4

from fastapi import APIRouter, HTTPException
from fastapi.responses import FileResponse
from pydantic import BaseModel, Field

router = APIRouter(prefix="/api/local-worlds", tags=["local-worlds"])

ROOT = Path(os.environ.get("SF_DATA_DIR", Path(__file__).resolve().parents[1] / "data")) / "local-worlds"
PROJECT_ROOT = Path(__file__).resolve().parents[1]
NO_WINDOW = getattr(subprocess, "CREATE_NO_WINDOW", 0)





_SAFE_ID = re.compile(r"[A-Za-z0-9._-]+")


def _world_dir(world_id: str) -> Path:
    """Resolve ``data/local-worlds/<world_id>`` and reject path traversal."""
    if not _SAFE_ID.fullmatch(world_id) or world_id in {".", ".."}:
        raise HTTPException(status_code=404, detail="unknown world")
    directory = (ROOT / world_id).resolve()
    if ROOT.resolve() not in directory.parents or not directory.is_dir():
        raise HTTPException(status_code=404, detail="unknown world")
    return directory


@router.get("")
def list_worlds() -> list[dict]:
    """List every local world with its metadata and available files."""
    out: list[dict] = []
    if not ROOT.is_dir():
        return out
    for directory in sorted(ROOT.iterdir()):
        meta_file = directory / "world.json"
        if not directory.is_dir() or not meta_file.is_file():
            continue
        try:
            meta = json.loads(meta_file.read_text(encoding="utf-8"))
        except (OSError, ValueError):
            continue
        meta["id"] = directory.name
        meta["files"] = sorted(
            p.name for p in directory.iterdir() if p.is_file() and p.name != "world.json"
        )
        out.append(meta)
    return out


@router.get("/{world_id}")
def get_world(world_id: str) -> dict:
    directory = _world_dir(world_id)
    meta_file = directory / "world.json"
    if not meta_file.is_file():
        raise HTTPException(status_code=404, detail="unknown world")
    meta = json.loads(meta_file.read_text(encoding="utf-8"))
    meta["id"] = directory.name
    meta["files"] = sorted(
        p.name for p in directory.iterdir() if p.is_file() and p.name != "world.json"
    )
    return meta


@router.get("/{world_id}/files/{name}")
def get_file(world_id: str, name: str) -> FileResponse:
    directory = _world_dir(world_id)
    target = (directory / name).resolve()
    if directory not in target.parents or not target.is_file():
        raise HTTPException(status_code=404, detail="file not found")
    return FileResponse(target)
