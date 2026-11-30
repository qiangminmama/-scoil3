"""Low-poly preview GLB for in-browser viewing.

The pipeline emits full-resolution meshes (often 50-200 MB). Over a slow uplink
that never finishes loading in the browser, so the app serves a decimated
``preview.glb`` next to the original ``mesh.glb``. The full mesh stays available
for download.

``trimesh``'s quadric decimation drops UVs, so they are transferred back by
matching simplified vertices to their original positions (edge collapse keeps
most original positions), with an adjacent-face fallback for the rest.
"""

from __future__ import annotations

from pathlib import Path

import numpy as np
import trimesh

TARGET_FACES = 150_000
PREVIEW_NAME = "preview.glb"


def preview_path(mesh_path: Path) -> Path:
    return Path(mesh_path).with_name(PREVIEW_NAME)


def build(mesh_path: Path, out_path: Path | None = None,
          target_faces: int = TARGET_FACES) -> bool:
    """Write a decimated, textured preview next to ``mesh_path``.

    Returns False when the source is already small enough (nothing written).
    """
    mesh_path = Path(mesh_path)
    out_path = Path(out_path) if out_path else preview_path(mesh_path)
    scene = trimesh.load(str(mesh_path), process=False)
    mesh = scene.dump(concatenate=True) if hasattr(scene, "dump") else scene
    if len(mesh.faces) <= target_faces:
        return False

    visual = getattr(mesh, "visual", None)
    uv = getattr(visual, "uv", None)
    image = getattr(getattr(visual, "material", None), "image", None)

    simple = mesh.simplify_quadric_decimation(face_count=target_faces)

    if uv is not None and image is not None:
        uv = np.asarray(uv, dtype=float)[:, :2]
        quantized = np.round(np.asarray(mesh.vertices, dtype=float), 5)
        table: dict = {}
        for index, row in enumerate(map(tuple, quantized)):
            table.setdefault(row, index)
        mapped = np.array(
            [table.get(tuple(row), -1) for row in np.round(np.asarray(simple.vertices), 5)]
        )
        hit = mapped >= 0
        new_uv = np.zeros((len(simple.vertices), 2), dtype=float)
        new_uv[hit] = uv[mapped[hit]]
        if not hit.all():
            for face in simple.faces:
                for vertex in face:
                    if hit[vertex]:
                        continue
                    for other in face:
                        if hit[other]:
                            new_uv[vertex] = new_uv[other]
                            hit[vertex] = True
                            break
        simple.visual = trimesh.visual.TextureVisuals(uv=new_uv, image=image)

    out_path.parent.mkdir(parents=True, exist_ok=True)
    tmp = out_path.with_name(out_path.stem + ".tmp.glb")
    simple.export(str(tmp), file_type="glb")
    tmp.replace(out_path)
    return True
