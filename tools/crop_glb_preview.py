"""Crop a GLB by face centroids for close-up inspection; not a deliverable."""
import argparse
from pathlib import Path

import numpy as np
import trimesh


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--mesh", required=True)
    ap.add_argument("--out", required=True)
    ap.add_argument("--xmin", type=float, required=True)
    ap.add_argument("--xmax", type=float, required=True)
    ap.add_argument("--zmin", type=float, required=True)
    ap.add_argument("--zmax", type=float, required=True)
    args = ap.parse_args()

    source = trimesh.load(args.mesh)
    if isinstance(source, trimesh.Scene):
        geoms = source.geometry.items()
    else:
        geoms = [("mesh", source)]
    out_scene = trimesh.Scene()
    kept_faces = 0
    for name, mesh in geoms:
        if not isinstance(mesh, trimesh.Trimesh) or not len(mesh.faces):
            continue
        centers = mesh.triangles_center
        keep = ((centers[:, 0] >= args.xmin) & (centers[:, 0] <= args.xmax)
                & (centers[:, 2] >= args.zmin) & (centers[:, 2] <= args.zmax))
        if not keep.any():
            continue
        part = mesh.copy()
        part.update_faces(keep)
        part.remove_unreferenced_vertices()
        out_scene.add_geometry(part, geom_name=name)
        kept_faces += len(part.faces)
    if not kept_faces:
        raise SystemExit("crop contains no triangle centroids")
    out = Path(args.out)
    out.parent.mkdir(parents=True, exist_ok=True)
    out.write_bytes(out_scene.export(file_type="glb"))
    print("CROP_PREVIEW_DONE", out, "faces", kept_faces, "geometries", len(out_scene.geometry))


if __name__ == "__main__":
    main()
