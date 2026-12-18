"""Verifiable facts about a GLB: mesh components, bbox, texture sizes.

Usage: python tools/pixal3d/inspect_glb.py <file.glb>
"""
from __future__ import annotations

import io
import json
import struct
import sys
from pathlib import Path

import numpy as np
import trimesh
from PIL import Image
from scipy.sparse.csgraph import connected_components


def read_glb(path: Path):
    """Return (json_dict, bin_bytes) from a binary glTF container."""
    raw = path.read_bytes()
    magic, _ver, _length = struct.unpack_from("<III", raw, 0)
    assert magic == 0x46546C67, "not a GLB"
    off = 12
    doc, blob = None, b""
    while off < len(raw):
        clen, ctype = struct.unpack_from("<II", raw, off)
        chunk = raw[off + 8: off + 8 + clen]
        if ctype == 0x4E4F534A:
            doc = json.loads(chunk)
        elif ctype == 0x004E4942:
            blob = chunk
        off += 8 + clen + ((4 - clen % 4) % 4)
    return doc, blob


def texture_report(doc: dict, blob: bytes) -> None:
    views = doc.get("bufferViews") or []
    print(f"images      {len(doc.get('images') or [])}")
    for i, img in enumerate(doc.get("images") or []):
        bv = views[img["bufferView"]]
        start = bv.get("byteOffset", 0)
        data = blob[start: start + bv["byteLength"]]
        try:
            im = Image.open(io.BytesIO(data))
            print(f"  [{i}] {img.get('mimeType', '?'):12s} {im.size[0]}x{im.size[1]} "
                  f"{im.mode} {len(data) / 1024:.0f} KB")
        except Exception as exc:  # noqa: BLE001
            print(f"  [{i}] unreadable: {exc}")


def component_report(mesh: trimesh.Trimesh) -> None:
    raw = trimesh.graph.connected_components(mesh.face_adjacency, min_len=1)
    welded_mesh = mesh.copy()
    welded_mesh.merge_vertices()
    welded = trimesh.graph.connected_components(welded_mesh.face_adjacency, min_len=1)
    print(f"components  {len(raw)} raw / {len(welded)} after welding duplicate "
          f"vertices (GLB stores one vertex per UV-corner, so the raw count "
          f"overstates holes)")
    raw.sort(key=len, reverse=True)
    for rank, faces in enumerate(raw[:8]):
        pts = mesh.vertices[np.unique(mesh.faces[faces])]
        lo, hi = pts.min(0), pts.max(0)
        size, centre = hi - lo, (lo + hi) / 2
        print(f"  #{rank:<2d} faces={len(faces):>7d} size=({size[0]:.3f},{size[1]:.3f},{size[2]:.3f})"
              f" centre=({centre[0]:+.3f},{centre[1]:+.3f},{centre[2]:+.3f})")


def main(path: str) -> int:
    p = Path(path)
    print(f"file        {p.name}  {p.stat().st_size / 1024 / 1024:.2f} MB")
    doc, blob = read_glb(p)
    print(f"extensions  {doc.get('extensionsUsed') or []}")

    scene = trimesh.load(p, force="scene")
    for name, g in scene.geometry.items():
        if not isinstance(g, trimesh.Trimesh):
            print(f"  {name}: {type(g).__name__}")
            continue
        print(f"mesh        v={len(g.vertices)} f={len(g.faces)} "
              f"watertight={g.is_watertight} volume={g.volume:.5f}")
        print(f"bbox        {g.extents[0]:.3f} x {g.extents[1]:.3f} x {g.extents[2]:.3f}")
        component_report(g)

    texture_report(doc, blob)
    print(json.dumps({"ok": True}))
    return 0


if __name__ == "__main__":
    sys.exit(main(sys.argv[1] if len(sys.argv) > 1 else "model.glb"))
