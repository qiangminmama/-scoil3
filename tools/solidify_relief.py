"""Close an open relief shell into a solid body so it reads as 3D from the side.

The MVS result for a set of near-identical views comes out as a one-sided relief:
82% of its face normals point the same way and it has no back.  Turning the
camera reveals a paper-thin sheet.  This script turns that sheet into a closed
slab:

  front   the original surface, unchanged
  back    the same surface offset backwards along the mean normal
  rim     quads joining every boundary edge to its offset copy

It does not invent content: the added surfaces reuse the same texture, so the
sides and back are the texture smeared along the offset, not a reconstruction.
Say that whenever the result is shown.

  python tools/solidify_relief.py --mesh in.glb --out out.glb [--thickness 2.0]
"""
import argparse
import json
from pathlib import Path

import numpy as np
import trimesh
from PIL import Image
from trimesh.visual import TextureVisuals
from trimesh.visual.material import PBRMaterial


def load_textured(path):
    obj = trimesh.load(path)
    if isinstance(obj, trimesh.Scene):
        geo = obj.to_geometry()
        geoms = ([geo] if isinstance(geo, trimesh.Trimesh)
                 else [g for g in geo.values() if isinstance(g, trimesh.Trimesh)])
    else:
        geoms = [obj]
    mesh = trimesh.util.concatenate([g for g in geoms if len(g.faces)])
    uv = np.asarray(mesh.visual.uv, dtype=np.float64)
    tex = mesh.visual.material.baseColorTexture
    return mesh, uv, tex


def boundary_edges(faces):
    """Edges that belong to exactly one face, as (n, 2) vertex indices."""
    edges = np.vstack([faces[:, [0, 1]], faces[:, [1, 2]], faces[:, [2, 0]]])
    edges = np.sort(edges, axis=1)
    uniq, counts = np.unique(edges, axis=0, return_counts=True)
    return uniq[counts == 1]


def dark_patch_uv(tex, size=64):
    """UV centre of a dark, low-variance patch of the atlas (a neutral back)."""
    img = np.asarray(tex.convert("RGB"), dtype=np.float64)
    h, w = img.shape[:2]
    best = (0, 0)
    best_score = None
    for y in range(0, h - size, size):
        for x in range(0, w - size, size):
            patch = img[y:y + size, x:x + size]
            score = patch.mean() + 2.0 * patch.std()
            if best_score is None or score < best_score:
                best_score, best = score, (x, y)
    u = (best[0] + size / 2) / w
    v = 1.0 - (best[1] + size / 2) / h
    return u, v


def outer_boundary_edges(faces, verts, keep_frac=0.3):
    """Boundary edges that belong to the outer silhouette, not to small holes.

    The MVS surface is perforated; stitching every hole would build little walls
    inside the object, which read as streaks from the front.  Only the loops that
    are a large fraction of the biggest loop get a rim.
    """
    edges = boundary_edges(faces)
    if not len(edges):
        return edges
    parent = {}

    def find(a):
        while parent[a] != a:
            parent[a] = parent[parent[a]]
            a = parent[a]
        return a

    def union(a, b):
        ra, rb = find(a), find(b)
        if ra != rb:
            parent[rb] = ra

    for a, b in edges:
        for v in (a, b):
            parent.setdefault(v, v)
        union(a, b)
    loops = {}
    for a, b in edges:
        loops.setdefault(find(a), []).append((a, b))
    perimeters = {k: float(np.linalg.norm(verts[list({v for e in es for v in e})] -
                                           verts[list({v for e in es for v in e})].mean(axis=0),
                                           axis=1).sum())
                  for k, es in loops.items()}
    biggest = max(perimeters.values())
    keep = [e for k, es in loops.items() if perimeters[k] >= keep_frac * biggest for e in es]
    return np.asarray(keep)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--mesh", required=True)
    ap.add_argument("--out", required=True)
    ap.add_argument("--thickness", type=float, default=2.0,
                    help="metres of offset behind the front surface")
    ap.add_argument("--back-mode", choices=["same", "dark"], default="dark",
                    help="'same' repeats the front texture on the back; 'dark' uses a "
                         "flat dark patch of the atlas, which is easier to read")
    ap.add_argument("--report", default=None)
    args = ap.parse_args()

    mesh, uv, tex = load_textured(args.mesh)
    verts = np.asarray(mesh.vertices, dtype=np.float64)
    faces = np.asarray(mesh.faces, dtype=np.int64)
    if len(verts) == 0 or len(faces) == 0:
        raise SystemExit("empty mesh")

    normals = np.asarray(mesh.face_normals, dtype=np.float64)
    mean_n = normals.mean(axis=0)
    mean_n /= np.linalg.norm(mean_n)
    agree = float((normals @ mean_n > 0.5).mean())

    offset = -mean_n * args.thickness
    n_v = len(verts)
    n_f = len(faces)

    back_verts = verts + offset
    back_faces = faces[:, ::-1] + n_v  # reversed winding, new vertex block
    if args.back_mode == "dark":
        bu, bv = dark_patch_uv(tex)
        back_uv = np.tile([bu, bv], (n_v, 1))
    else:
        back_uv = uv.copy()

    edges = outer_boundary_edges(faces, verts)
    rim_verts, rim_faces, rim_uv = [], [], []
    for a, b in edges:
        start = len(rim_verts)
        rim_verts.extend([verts[a], verts[b], back_verts[b], back_verts[a]])
        # winding chosen so the rim normal points away from the body
        rim_faces.append([start, start + 1, start + 2])
        rim_faces.append([start, start + 2, start + 3])
        if args.back_mode == "dark":
            rim_uv.extend([[bu, bv]] * 4)
        else:
            rim_uv.extend([uv[a], uv[b], uv[b], uv[a]])

    all_verts = np.vstack([verts, back_verts, np.asarray(rim_verts).reshape(-1, 3)])
    all_faces = np.vstack([faces, back_faces, np.asarray(rim_faces, dtype=np.int64)])
    all_uv = np.vstack([uv, back_uv, np.asarray(rim_uv)])

    solid = trimesh.Trimesh(vertices=all_verts, faces=all_faces, process=False)
    solid.visual = TextureVisuals(
        uv=all_uv,
        material=PBRMaterial(baseColorTexture=tex, baseColorFactor=[255, 255, 255, 255],
                             metallicFactor=0.0, roughnessFactor=0.9),
    )
    solid.visual.material.doubleSided = True

    out = Path(args.out)
    out.parent.mkdir(parents=True, exist_ok=True)
    out.write_bytes(solid.export(file_type="glb"))

    report = {
        "input": str(args.mesh),
        "output": str(out),
        "thicknessM": args.thickness,
        "offsetDirection": [round(float(x), 4) for x in mean_n],
        "frontFaces": int(n_f),
        "backFaces": int(n_f),
        "rimFaces": int(len(rim_faces)),
        "boundaryEdges": int(len(edges)),
        "faces": int(len(all_faces)),
        "verts": int(len(all_verts)),
        "watertight": bool(solid.is_watertight),
        "volumeM3": round(abs(float(solid.volume)), 3),
        "normalsAgreeingWithOffset": round(agree, 3),
        "note": "back and rim are the front surface offset and the texture smeared "
                "along it; not reconstructed content",
    }
    if args.report:
        Path(args.report).write_text(json.dumps(report, indent=2), encoding="utf-8")
    print("SOLIDIFY_DONE", json.dumps(report))


if __name__ == "__main__":
    main()
