import json
import sys
import numpy as np
import trimesh

source, output = sys.argv[1], sys.argv[2]
mesh = trimesh.load(source, force="mesh", process=False, skip_materials=True)
v = np.asarray(mesh.vertices, dtype=float)
mn, mx = v.min(axis=0), v.max(axis=0)
extent = mx - mn
up = int(np.argmin(extent))  # smallest extent is vertical for this scan
horizontal = [i for i in range(3) if i != up]
# Build a transform so the vertical axis becomes Z and horizontal axes X/Y.
perm = [horizontal[0], horizontal[1], up]
sign = 1.0
verts = np.stack([v[:, perm[0]], v[:, perm[1]], v[:, perm[2]]], axis=1)
mesh = trimesh.Trimesh(vertices=verts, faces=mesh.faces, process=False)
# Keep the actual metric bounds; only normalize for the CAD sheet later.
zmin, zmax = verts[:, 2].min(), verts[:, 2].max()
levels = np.linspace(zmin + 0.05 * (zmax - zmin), zmax - 0.05 * (zmax - zmin), 5)
sections = []
for level in levels:
    try:
        section = mesh.section(plane_origin=[0, 0, float(level)], plane_normal=[0, 0, 1])
    except Exception:
        section = None
    paths = []
    if section is not None:
        for path in section.discrete:
            # path is Nx3 in the mesh coordinate system; project to horizontal axes
            p = np.asarray(path, dtype=float)
            p = p[:, horizontal]
            if len(p) >= 2:
                paths.append(p.tolist())
    sections.append({"z": float(level), "paths": paths})

# Footprint from all vertices in the horizontal plane (actual measured extent).
h = verts[:, :2]
shp = {
    "source": source,
    "upAxis": int(up),
    "bounds3d": [mn.tolist(), mx.tolist()],
    "horizontalBounds": [h.min(axis=0).tolist(), h.max(axis=0).tolist()],
    "zRange": [float(zmin), float(zmax)],
    "sections": sections,
}
with open(output, "w", encoding="utf-8") as f:
    json.dump(shp, f)
print("sections", len(sections), "paths", sum(len(s["paths"]) for s in sections))
