"""Model a stone lantern from parts, with real UVs and per-part materials.

The earlier revolve was a lathe of one silhouette: geometry OK, material wrong
(orthographic wrap, 2x texel-density loss on the sides, single-sided features
repeated around the axis).  This builds the object the way it is actually made:

  plinth / lower moulding / shaft / mid ring / light box with four lattice
  windows / roof / finial

Every part gets a box-projected UV at a fixed texel density, and the textures are
crops of the reference photograph (stone, moss, dark window interior) tiled with
mirror symmetry so seams do not show.

This is modelling, not reconstruction: the shapes follow the photograph, the
hidden sides are assumed symmetric, and the materials are cut from a single view.

  python tools/build_stone_lantern.py --image view_00.png --out lantern.glb
"""
import argparse
import json
from pathlib import Path

import numpy as np
import trimesh
import trimesh.visual
from PIL import Image
from trimesh.visual import TextureVisuals
from trimesh.visual.material import PBRMaterial

TILE_M = 0.42          # metres of surface per texture tile
TEX_PX = 512

# crops in the reference image (x0, y0, x1, y1) - measured on view_00.png
CROPS = {
    "stone": (370, 480, 465, 610),
    "moss": (300, 160, 480, 215),
    "roofstone": (300, 252, 520, 286),
    "window": (392, 300, 500, 388),
}


def mirror_tile(img, size=TEX_PX, target_luma=None):
    """Mirror-symmetric tiling: no seams.  Optional brightness normalisation."""
    img = img.convert("RGB")
    half = img.resize((size // 2, size // 2), Image.LANCZOS)
    w, h = half.size
    out = Image.new("RGB", (w * 2, h * 2))
    out.paste(half, (0, 0))
    out.paste(half.transpose(Image.FLIP_LEFT_RIGHT), (w, 0))
    out.paste(half.transpose(Image.FLIP_TOP_BOTTOM), (0, h))
    out.paste(half.transpose(Image.ROTATE_180), (w, h))
    if target_luma:
        arr = np.asarray(out, dtype=np.float32)
        luma = 0.299 * arr[..., 0] + 0.587 * arr[..., 1] + 0.114 * arr[..., 2]
        gain = target_luma / max(float(luma.mean()), 1.0)
        gain = float(np.clip(gain, 0.5, 3.0))
        arr = np.clip(arr * gain, 0, 255).astype(np.uint8)
        out = Image.fromarray(arr)
    return out


def box_uv(mesh, tile=TILE_M):
    """Per-face box projection: u,v from the two axes least aligned with the normal."""
    m = mesh.copy()
    m.unmerge_vertices()
    normals = np.asarray(m.face_normals)
    verts = np.asarray(m.vertices)
    uv = np.zeros((len(verts), 2))
    for fi, tri in enumerate(m.faces):
        ax = int(np.argmax(np.abs(normals[fi])))
        a, b = [i for i in range(3) if i != ax]
        for vi in tri:
            uv[vi] = [verts[vi][a] / tile, verts[vi][b] / tile]
    return m, uv


def prism(w0, w1, h, cx, cz, y0):
    """Square frustum: width w0 at the bottom, w1 at the top."""
    half0, half1 = w0 / 2, w1 / 2
    v = []
    for y, half in ((y0, half0), (y0 + h, half1)):
        for dx, dz in ((-1, -1), (1, -1), (1, 1), (-1, 1)):
            v.append([cx + dx * half, y, cz + dz * half])
    f = [[0, 1, 2], [0, 2, 3],            # bottom
         [4, 6, 5], [4, 7, 6],            # top
         [0, 1, 5], [0, 5, 4],            # -z
         [1, 2, 6], [1, 6, 5],            # +x
         [2, 3, 7], [2, 7, 6],            # +z
         [3, 0, 4], [3, 4, 7]]            # -x
    return trimesh.Trimesh(vertices=np.asarray(v, float), faces=np.asarray(f), process=False)


def pyramid(w, h, cx, cz, y0):
    half = w / 2
    v = [[cx - half, y0, cz - half], [cx + half, y0, cz - half],
         [cx + half, y0, cz + half], [cx - half, y0, cz + half],
         [cx, y0 + h, cz]]
    f = [[0, 1, 4], [1, 2, 4], [2, 3, 4], [3, 0, 4], [0, 3, 2], [0, 2, 1]]
    return trimesh.Trimesh(vertices=np.asarray(v, float), faces=np.asarray(f), process=False)


def sphere(r, cx, cy, cz, subdiv=2):
    m = trimesh.creation.icosphere(subdivisions=subdiv, radius=r)
    m.apply_translation([cx, cy, cz])
    return m


def lattice(w, h, y0, z, bars=3):
    """Four thin bars across a window opening, standing slightly proud."""
    parts = []
    for i in range(bars):
        x = -w / 2 + w * (i + 1) / (bars + 1)
        parts.append(trimesh.creation.box(extents=[0.012, h, 0.02]))
        parts[-1].apply_translation([x, y0 + h / 2, z])
    for j in range(2):
        y = y0 + h * (j + 1) / 3
        parts.append(trimesh.creation.box(extents=[w, 0.012, 0.02]))
        parts[-1].apply_translation([0, y, z])
    return parts


def lantern(height=2.05):
    """Returns a list of (part_name, mesh) in metres, base at y=0."""
    s = height / 2.05
    parts = []
    parts.append(("stone", prism(0.86 * s, 0.80 * s, 0.16 * s, 0, 0, 0)))
    parts.append(("stone", prism(0.70 * s, 0.62 * s, 0.10 * s, 0, 0, 0.16 * s)))
    parts.append(("stone", prism(0.40 * s, 0.34 * s, 0.62 * s, 0, 0, 0.26 * s)))
    parts.append(("stone", prism(0.58 * s, 0.62 * s, 0.09 * s, 0, 0, 0.88 * s)))

    box_y = 0.97 * s
    box_h = 0.40 * s
    box_w = 0.50 * s
    parts.append(("stone", prism(box_w, box_w, box_h, 0, 0, box_y)))
    # window openings: dark inset panel plus lattice bars on all four faces
    for sign in (-1, 1):
        z = sign * (box_w / 2 + 0.004)
        panel = trimesh.creation.box(extents=[box_w * 0.62, box_h * 0.66, 0.006])
        panel.apply_translation([0, box_y + box_h / 2, z])
        parts.append(("window", panel))
        for bar in lattice(box_w * 0.62, box_h * 0.66, box_y + box_h * 0.17, z + sign * 0.008):
            parts.append(("stone", bar))
        x = sign * (box_w / 2 + 0.004)
        panel = trimesh.creation.box(extents=[0.006, box_h * 0.66, box_w * 0.62])
        panel.apply_translation([x, box_y + box_h / 2, 0])
        parts.append(("window", panel))
        side_bars = []
        for i in range(3):
            zz = -box_w * 0.31 + box_w * 0.62 * (i + 1) / 4
            b = trimesh.creation.box(extents=[0.02, box_h * 0.66, 0.012])
            b.apply_translation([x + sign * 0.008, box_y + box_h / 2, zz])
            side_bars.append(b)
        for j in range(2):
            b = trimesh.creation.box(extents=[0.02, 0.012, box_w * 0.62])
            b.apply_translation([x + sign * 0.008, box_y + box_h * (0.17 + 0.33 * (j + 1)), 0])
            side_bars.append(b)
        parts.extend(("stone", b) for b in side_bars)

    roof_y = box_y + box_h
    parts.append(("roofstone", prism(0.78 * s, 0.66 * s, 0.05 * s, 0, 0, roof_y)))
    parts.append(("moss", pyramid(1.05 * s, 0.26 * s, 0, 0, roof_y + 0.05 * s)))
    parts.append(("roofstone", prism(0.30 * s, 0.24 * s, 0.07 * s, 0, 0, roof_y + 0.31 * s)))
    parts.append(("stone", sphere(0.10 * s, 0, roof_y + 0.44 * s, 0)))
    return parts


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--image", required=True)
    ap.add_argument("--out", required=True)
    ap.add_argument("--height", type=float, default=2.05)
    ap.add_argument("--report", default=None)
    ap.add_argument("--textures-out", default=None, help="directory to dump the three tiles")
    ap.add_argument("--crop-stone", nargs=4, type=int, default=None,
                    metavar=("X0", "Y0", "X1", "Y1"), help="override the stone crop")
    args = ap.parse_args()
    if args.crop_stone:
        CROPS["stone"] = tuple(args.crop_stone)

    src = Image.open(args.image).convert("RGB")
    # stone is read as albedo: normalise the crop brightness so the model is not
    # as dark as the shadowed patch it came from
    tiles = {name: mirror_tile(src.crop(box),
                               target_luma=155 if name == "stone" else
                                           135 if name == "roofstone" else
                                           120 if name == "moss" else None)
             for name, box in CROPS.items()}
    if args.textures_out:
        out_dir = Path(args.textures_out)
        out_dir.mkdir(parents=True, exist_ok=True)
        for name, img in tiles.items():
            img.save(out_dir / f"{name}.png")

    groups = {}
    for mat, mesh in lantern(args.height):
        groups.setdefault(mat, []).append(mesh)

    scene = trimesh.Scene()
    stats = {}
    for mat, meshes in groups.items():
        merged = trimesh.util.concatenate(meshes)
        projected, uv = box_uv(merged)
        projected.visual = TextureVisuals(
            uv=uv,
            material=PBRMaterial(baseColorTexture=tiles[mat],
                                 baseColorFactor=[255, 255, 255, 255],
                                 metallicFactor=0.0, roughnessFactor=0.9),
        )
        scene.add_geometry(projected, geom_name=mat)
        stats[mat] = {"faces": int(len(projected.faces)), "verts": int(len(projected.vertices))}

    out = Path(args.out)
    out.parent.mkdir(parents=True, exist_ok=True)
    out.write_bytes(scene.export(file_type="glb"))
    report = {"parts": stats, "heightM": args.height, "tileM": TILE_M,
              "texturePx": TEX_PX,
              "totalFaces": int(sum(v["faces"] for v in stats.values())),
              "note": "modelled from the reference photograph; hidden sides assumed "
                      "symmetric; materials are crops of one view, tiled"}
    if args.report:
        Path(args.report).write_text(json.dumps(report, indent=2), encoding="utf-8")
    print("BUILD_DONE", json.dumps(report))


if __name__ == "__main__":
    main()
