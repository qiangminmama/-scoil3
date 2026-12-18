"""Build delivery LODs from the full-resolution GLB.

Writes, next to ``mesh.glb``:

* ``preview.glb`` - ~200k faces, the higher-quality download
* ``lod1.glb``    - ~60k faces, what the browser viewer loads

Decimation must keep texture coordinates: trimesh's quadric simplification
returns geometry only, and re-deriving UVs by vertex position puts 70% of the
vertices on borrowed coordinates (visibly smeared textures). MeshLab's
texture-aware quadric collapse does it properly, so it is used when available
(pymeshlab installed outside the venv, see SF_PYMESHLAB_PATH); the old
position-matching transfer remains only as a fallback.

The bake splits every vertex on a UV seam, so the source has two coincident
vertices per seam corner. MeshLab then sees a hole along each seam and is free
to move the two sides independently: the collapsed mesh opens hairline cracks
along every fold, and the dark background shows through them (this is what
looked like "black lines" in the viewer). The mesh is therefore welded by
position *before* decimation and split again on the resulting wedge UVs, so
the surface stays closed while the seams stay intact.

Both LODs carry a single base-colour JPEG instead of the four PBR maps: the
normal/metallic/AO maps are most of the bytes and add little at preview size.
"""

from __future__ import annotations

import argparse
import io
import os
import shutil
import sys
import time
from pathlib import Path

import numpy as np
import trimesh
from PIL import Image

PYMESHLAB_PATH = os.environ.get("SF_PYMESHLAB_PATH", "/opt/wm-data/pylibs")
if PYMESHLAB_PATH not in sys.path:
    sys.path.append(PYMESHLAB_PATH)
try:
    import pymeshlab
except Exception:  # pragma: no cover - the fallback path still runs
    pymeshlab = None


def base_image(material) -> Image.Image | None:
    """Base colour map of either a PBRMaterial or a SimpleMaterial."""
    for attr in ("baseColorTexture", "image"):
        value = getattr(material, attr, None)
        value = getattr(value, "image", value)
        if isinstance(value, Image.Image):
            return value
    return None


def map_image(material, attr: str) -> Image.Image | None:
    """Normal/occlusion map of a PBRMaterial, if the source carries one."""
    value = getattr(material, attr, None)
    value = getattr(value, "image", value)
    return value if isinstance(value, Image.Image) else None


def _resize(image: Image.Image, limit: int) -> Image.Image:
    if max(image.size) <= limit:
        return image
    ratio = limit / max(image.size)
    size = (max(1, round(image.width * ratio)), max(1, round(image.height * ratio)))
    # BOX is a straight area average: LANCZOS' negative lobes ring across the
    # 1-texel corridors between atlas charts, which is what drew dark lines
    # along every fold in the 2048 LODs.
    return image.resize(size, Image.BOX)


def web_texture(image: Image.Image, limit: int) -> Image.Image:
    image = _resize(image.convert("RGB"), limit)
    # trimesh re-encodes PNG as PNG; a PIL image whose format is JPEG is
    # written through unchanged, which is what keeps the LOD small.
    buffer = io.BytesIO()
    image.save(buffer, format="JPEG", quality=90)
    buffer.seek(0)
    jpeg = Image.open(buffer)
    jpeg.load()
    return jpeg


def web_normal(image: Image.Image, limit: int) -> Image.Image:
    """Normal maps keep PNG: JPEG ringing turns into shading noise."""
    image = _resize(image.convert("RGB"), limit)
    buffer = io.BytesIO()
    image.save(buffer, format="PNG", optimize=True)
    buffer.seek(0)
    png = Image.open(buffer)
    png.load()
    return png


def web_material(image: Image.Image, limit: int = 1024,
                 normal: Image.Image | None = None,
                 normal_limit: int = 1024) -> trimesh.visual.material.PBRMaterial:
    material = trimesh.visual.material.PBRMaterial(
        baseColorTexture=web_texture(image, limit),
        baseColorFactor=[255, 255, 255, 255],
        metallicFactor=0.0,
        roughnessFactor=0.85,
    )
    # The viewer loads preview.glb/lod1.glb, not the full mesh. Dropping the
    # normal map here was why web models looked flat even with a good bake.
    if normal is not None:
        material.normalTexture = web_normal(normal, normal_limit)
    return material


def weld_vertices(vertices: np.ndarray, faces: np.ndarray,
                  uv: np.ndarray) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Merge coincident vertices, keep one UV per face corner.

    Returns (welded vertices, remapped faces, corner uvs of shape [F, 3, 2]).
    """
    vertices = np.asarray(vertices, dtype=np.float64)
    key = np.round(vertices, 6)
    _unique, inverse = np.unique(key, axis=0, return_inverse=True)
    welded = np.zeros((int(inverse.max()) + 1, 3), dtype=np.float64)
    np.add.at(welded, inverse, vertices)
    welded /= np.bincount(inverse)[:, None]
    corner_uv = np.asarray(uv, dtype=np.float64)[faces]
    return welded, inverse[faces], corner_uv


def split_wedges(vertices: np.ndarray, faces: np.ndarray,
                 corner_uv: np.ndarray) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Undo the weld for export: one vertex per distinct (position, UV) pair."""
    vidx = faces.reshape(-1).astype(np.int64)
    uvq = np.round(corner_uv.reshape(-1, 2), 6)
    keys = np.column_stack([vidx, np.round(uvq * 1e6).astype(np.int64)])
    unique, inverse = np.unique(keys, axis=0, return_inverse=True)
    new_vertices = vertices[unique[:, 0]]
    new_uv = unique[:, 1:].astype(np.float64) / 1e6
    return new_vertices, inverse.reshape(-1, 3), new_uv


def _write_obj(path: Path, vertices: np.ndarray, faces: np.ndarray,
               corner_uv: np.ndarray) -> None:
    """OBJ with welded ``v`` and one ``vt`` per face corner.

    MeshLab's in-memory wedge attributes do not survive its own preconditions
    ("some faces without texture"), but an OBJ round-trip does, and OBJ is the
    only format that carries per-corner UVs natively.
    """
    flat = np.round(corner_uv.reshape(-1, 2), 6)
    unique_uv, uv_index = np.unique(flat, axis=0, return_inverse=True)
    uv_index = uv_index.reshape(-1, 3) + 1
    vertex_index = np.asarray(faces, dtype=np.int64) + 1
    with open(path, "w", encoding="ascii", newline="\n") as handle:
        np.savetxt(handle, vertices, fmt="v %.6f %.6f %.6f")
        np.savetxt(handle, unique_uv, fmt="vt %.6f %.6f")
        chunk = []
        for (a, b, c), (x, y, z) in zip(vertex_index, uv_index):
            chunk.append(f"f {a}/{x} {b}/{y} {c}/{z}")
            if len(chunk) >= 100_000:
                handle.write("\n".join(chunk) + "\n")
                chunk.clear()
        if chunk:
            handle.write("\n".join(chunk) + "\n")


def _read_obj(path: Path) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Read back vertex/corner-UV pairs; MeshLab writes them as ``f v/vt``."""
    vertices, uvs, face_v, face_t = [], [], [], []
    with open(path, "r", encoding="ascii", errors="replace") as handle:
        for line in handle:
            if line.startswith("vt "):
                uvs.append(line.split(None, 3)[1:3])
            elif line.startswith("v "):
                vertices.append(line.split(None, 4)[1:4])
            elif line.startswith("f "):
                tokens = line.split()[1:4]
                face_v.append([int(t.split("/")[0]) - 1 for t in tokens])
                face_t.append([int(t.split("/")[1]) - 1 for t in tokens])
    return (np.asarray(vertices, dtype=np.float64),
            np.asarray(face_v, dtype=np.int64),
            np.asarray(uvs, dtype=np.float64)[np.asarray(face_t, dtype=np.int64)])


def export_glb(mesh: trimesh.Trimesh, path: Path) -> None:
    """Write a GLB that carries NORMAL.

    trimesh writes the NORMAL accessor only when the normals are already
    cached, and a mesh built with ``process=False`` never computes them; the
    GLB then loads in three.js as a completely black model.
    """
    _ = mesh.vertex_normals
    temporary = path.with_name(path.stem + ".tmp.glb")
    mesh.export(str(temporary), file_type="glb")
    temporary.replace(path)


def simplify_textured(mesh: trimesh.Trimesh, target_faces: int, out_path: Path,
                      texture_limit: int) -> bool:
    """Weld, collapse with texture coords preserved, split back on the seams."""
    image = base_image(getattr(mesh.visual, "material", None))
    normal = map_image(getattr(mesh.visual, "material", None), "normalTexture")
    uv = getattr(mesh.visual, "uv", None)
    if pymeshlab is None or image is None or uv is None:
        return False
    welded, faces, corner_uv = weld_vertices(mesh.vertices, mesh.faces, uv)
    workdir = out_path.with_name(out_path.stem + "-work")
    shutil.rmtree(workdir, ignore_errors=True)
    workdir.mkdir(parents=True)
    try:
        source_obj = workdir / "source.obj"
        _write_obj(source_obj, welded, faces, corner_uv)
        scene = pymeshlab.MeshSet()
        scene.load_new_mesh(str(source_obj))
        scene.apply_filter(
            "meshing_decimation_quadric_edge_collapse_with_texture",
            targetfacenum=int(target_faces),
            qualitythr=1.0,
            optimalplacement=True,
            extratcoordw=1.0,
        )
        decimated_obj = workdir / "decimated.obj"
        scene.save_current_mesh(str(decimated_obj))
        vertices, faces, corner_uv = _read_obj(decimated_obj)
        vertices, faces, uv = split_wedges(vertices, faces, corner_uv)
        result = trimesh.Trimesh(vertices=vertices, faces=faces, process=False)
        result.visual = trimesh.visual.TextureVisuals(
            uv=uv, material=web_material(image, texture_limit, normal, texture_limit))
        export_glb(result, out_path)
        return True
    finally:
        shutil.rmtree(workdir, ignore_errors=True)


def transfer_visual(source: trimesh.Trimesh, simple: trimesh.Trimesh,
                    texture_limit: int = 1024) -> None:
    """Fallback: borrow UVs from the original vertex at the same position."""
    visual = getattr(source, "visual", None)
    uv = getattr(visual, "uv", None)
    image = base_image(getattr(visual, "material", None))
    normal = map_image(getattr(visual, "material", None), "normalTexture")
    if uv is None or image is None:
        return
    uv = np.asarray(uv, dtype=float)[:, :2]
    table: dict = {}
    for index, row in enumerate(map(tuple, np.round(np.asarray(source.vertices, dtype=float), 5))):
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
    simple.visual = trimesh.visual.TextureVisuals(
        uv=new_uv, material=web_material(image, texture_limit, normal, texture_limit))


def build(source_path: Path, target_faces: int, out_path: Path,
          texture_limit: int = 1024) -> bool:
    start = time.time()
    scene = trimesh.load(str(source_path), process=False)
    mesh = scene.dump(concatenate=True) if hasattr(scene, "dump") else scene
    faces = len(mesh.faces)
    if faces <= target_faces:
        return False
    out_path.parent.mkdir(parents=True, exist_ok=True)
    done = False
    if pymeshlab is not None:
        try:
            done = simplify_textured(mesh, target_faces, out_path, texture_limit)
        except Exception as exc:
            print(f"  textured decimation failed ({exc}); using position transfer", file=sys.stderr,
                  flush=True)
    if not done:
        # The fallback has no wedge UVs either, but welding still stops the
        # seam duplicates from being read as open borders -- which is what
        # tears cracks along every fold once the surface is collapsed.
        uv = getattr(mesh.visual, "uv", None)
        welded, faces, _corners = weld_vertices(
            mesh.vertices, mesh.faces,
            np.zeros((len(mesh.vertices), 2)) if uv is None else uv)
        simple = trimesh.Trimesh(welded, faces, process=False)
        simple = simple.simplify_quadric_decimation(face_count=target_faces)
        transfer_visual(mesh, simple, texture_limit)
        export_glb(simple, out_path)
    size = out_path.stat().st_size / 1048576
    print(f"  {out_path.name}: {faces} -> {target_faces} faces, {size:.2f} MB, "
          f"{time.time() - start:.1f}s, textured={done}", flush=True)
    return True


def main() -> int:
    parser = argparse.ArgumentParser()
    parser.add_argument("mesh")
    parser.add_argument("--preview-faces", type=int, default=200_000)
    parser.add_argument("--lod1-faces", type=int, default=60_000)
    parser.add_argument("--skip-preview", action="store_true")
    parser.add_argument("--skip-lod1", action="store_true")
    args = parser.parse_args()

    mesh = Path(args.mesh)
    if not mesh.is_file():
        print(f"missing {mesh}", file=sys.stderr)
        return 2
    root = mesh.parent
    preview_path = root / "preview.glb"
    preview_built = False
    if not args.skip_preview:
        preview_built = build(mesh, args.preview_faces, preview_path, texture_limit=2048)
    if not args.skip_lod1:
        # Deriving the 60k LOD from the 200k result is visually equivalent and
        # skips a second pass over the full-resolution mesh.
        build(preview_path if preview_built else mesh, args.lod1_faces,
              root / "lod1.glb", texture_limit=2048)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
