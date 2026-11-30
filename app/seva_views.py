"""Multi-view frame sets produced by Stable Virtual Camera on GPU host A.

A run is a directory under ``data/seva-views/<id>/`` holding the anchor image
the trajectory was generated from, the generated frames, and ``run.json`` with
the measured runtime from the GPU host. Files are stored flat so serving them
needs only a single-segment name check.

These frames are camera-consistent views of one scene, which is what the
reconstruction pipeline needs; independently generated images of the same
prompt are not, and fail at camera calibration.
"""

from __future__ import annotations

import json
import os
import re
from pathlib import Path

from fastapi import APIRouter, HTTPException
from fastapi.responses import FileResponse

router = APIRouter(prefix="/api/seva-views", tags=["seva-views"])

ROOT = Path(os.environ.get("SF_DATA_DIR", Path(__file__).resolve().parents[1] / "data")) / "seva-views"

_SAFE_ID = re.compile(r"[A-Za-z0-9._-]+")
_FRAME = re.compile(r"frame-(\d+)\.png")


def _run_dir(run_id: str) -> Path:
    if not _SAFE_ID.fullmatch(run_id) or run_id in {".", ".."}:
        raise HTTPException(404, "unknown run")
    directory = (ROOT / run_id).resolve()
    if ROOT.resolve() not in directory.parents or not directory.is_dir():
        raise HTTPException(404, "unknown run")
    return directory


def _describe(directory: Path) -> dict:
    """Summarise one run directory: anchor, ordered frames and run metadata."""
    frames = []
    for path in directory.iterdir():
        match = _FRAME.fullmatch(path.name)
        if path.is_file() and match:
            frames.append((int(match.group(1)), path.name))
    frames.sort()

    def read_json(name: str) -> dict:
        path = directory / name
        if not path.is_file():
            return {}
        try:
            return json.loads(path.read_text(encoding="utf-8"))
        except (OSError, ValueError):
            return {}

    base = f"/api/seva-views/{directory.name}/files"
    anchor = directory / "anchor.png"
    mesh = directory / "mesh.glb"
    orbit_video = directory / "samples-rgb.mp4"
    input_video = directory / "input.mp4"
    return {
        "id": directory.name,
        "anchorUrl": f"{base}/anchor.png" if anchor.is_file() else None,
        "frameCount": len(frames),
        "frames": [{"index": index, "url": f"{base}/{name}"} for index, name in frames],
        "run": read_json("run.json"),
        "meshUrl": f"{base}/mesh.glb" if mesh.is_file() else None,
        "meshBytes": mesh.stat().st_size if mesh.is_file() else None,
        "geometry": read_json("geometry-report.json"),
        "sfm": read_json("sfm-report.json"),
        # The orbit video is the model's own encode of these same frames, kept
        # for playback: drift across the trajectory is far easier to see in
        # motion than in a grid of stills.
        "videoUrl": f"{base}/samples-rgb.mp4" if orbit_video.is_file() else None,
        "inputVideoUrl": f"{base}/input.mp4" if input_video.is_file() else None,
    }


@router.get("")
def list_runs() -> list[dict]:
    if not ROOT.is_dir():
        return []
    return [_describe(d) for d in sorted(ROOT.iterdir()) if d.is_dir()]


@router.get("/{run_id}")
def get_run(run_id: str) -> dict:
    return _describe(_run_dir(run_id))


_MEDIA_TYPES = {
    ".png": "image/png",
    ".jpg": "image/jpeg",
    ".jpeg": "image/jpeg",
    ".glb": "model/gltf-binary",
    ".json": "application/json",
    ".mp4": "video/mp4",
}


@router.get("/{run_id}/files/{name}")
def get_file(run_id: str, name: str) -> FileResponse:
    directory = _run_dir(run_id)
    if not _SAFE_ID.fullmatch(name) or name in {".", ".."}:
        raise HTTPException(404, "file not found")
    target = (directory / name).resolve()
    if directory not in target.parents or not target.is_file():
        raise HTTPException(404, "file not found")
    # .glb is not in the stdlib mimetypes table, so FileResponse would guess
    # text/plain for the mesh.
    return FileResponse(target, media_type=_MEDIA_TYPES.get(target.suffix.lower()))


def frame_paths(run_id: str) -> list[Path]:
    """Every generated frame of a run, in trajectory order.

    The anchor is deliberately excluded: the model conditioned on it and
    re-emitted it as frame 000, so passing both would hand reconstruction two
    images for one camera.
    """
    directory = _run_dir(run_id)
    frames = []
    for path in directory.iterdir():
        match = _FRAME.fullmatch(path.name)
        if path.is_file() and match:
            frames.append((int(match.group(1)), path))
    if not frames:
        raise HTTPException(422, "这组多视角结果还没有可用的视图。")
    frames.sort()
    return [path for _, path in frames]
