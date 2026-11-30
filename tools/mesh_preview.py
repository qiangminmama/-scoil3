"""Render a textured GLB from several angles into one contact sheet.

A small numpy z-buffer rasteriser with per-pixel UV sampling and one directional
light, so a mesh can be inspected without a GPU or a browser.  It is a diagnostic
renderer, not a production renderer: no shadows, no PBR, nearest-neighbour
texture sampling.

  python tools/mesh_preview.py --mesh <file.glb> --out fig.png \
         [--views 0,90,180,270] [--elev 12] [--size 384] [--zoom 1.0]
"""
import argparse
import json
from pathlib import Path

import numpy as np
import trimesh
from PIL import Image, ImageDraw, ImageFont

PAD = 8
LABEL = 22


def font(size=14):
    for name in ("consola.ttf", "arial.ttf", "segoeui.ttf"):
        p = Path("C:/Windows/Fonts") / name
        if p.exists():
            return ImageFont.truetype(str(p), size)
    return ImageFont.load_default()


def load(path):
    """Returns [(mesh, uv, texture_array), ...] so multi-material scenes render."""
    obj = trimesh.load(path)
    if isinstance(obj, trimesh.Scene):
        # keep per-geometry materials: to_geometry() would concatenate them and
        # every part would end up with the first texture
        geoms = [g for g in obj.geometry.values() if isinstance(g, trimesh.Trimesh)]
        for name in obj.graph.nodes_geometry:
            pass
    else:
        geoms = [obj]
    geoms = [g for g in geoms if len(g.faces)]
    parts = []
    for mesh in geoms:
        uv = None
        tex = None
        vcol = None
        vis = getattr(mesh.visual, "uv", None)
        if vis is not None:
            uv_candidate = np.asarray(vis, dtype=np.float64)
            mat = getattr(mesh.visual, "material", None)
            img = getattr(mat, "baseColorTexture", None) if mat is not None else None
            if img is not None:
                uv = uv_candidate
                tex = np.asarray(img.convert("RGB"))
        if tex is None:
            kind = getattr(mesh.visual, "kind", None)
            colors = getattr(mesh.visual, "vertex_colors", None)
            if kind == "vertex" and colors is not None and len(colors) == len(mesh.vertices):
                # keep 0-255 here: the compositor works in 0-255
                vcol = np.asarray(colors, dtype=np.float64)[:, :3]
            else:
                tex = np.full((8, 8, 3), 150, dtype=np.uint8)
                uv = np.zeros((len(mesh.vertices), 2))
        parts.append((mesh, uv, tex, vcol))
    return parts


def camera(azimuth_deg, elev_deg, center, radius):
    a = np.deg2rad(azimuth_deg)
    e = np.deg2rad(elev_deg)
    eye = center + radius * np.array([np.sin(a) * np.cos(e), np.sin(e), np.cos(a) * np.cos(e)])
    forward = center - eye
    forward /= np.linalg.norm(forward)
    right = np.cross(forward, np.array([0.0, 1.0, 0.0]))
    right /= np.linalg.norm(right)
    down = np.cross(forward, right)
    R = np.stack([right, down, forward])
    t = -R @ eye
    return R, t


def render(mesh, uv, tex, K, R, t, size, light, vcol=None, face_stride=1):
    fx, fy, cx, cy = K
    verts = np.asarray(mesh.vertices, dtype=np.float64)
    faces = np.asarray(mesh.faces)
    if tex is not None:
        tex_h, tex_w = tex.shape[:2]

    cam = verts @ R.T + t
    z = cam[:, 2]
    u = fx * cam[:, 0] / np.where(np.abs(z) < 1e-9, 1e-9, z) + cx
    v = fy * cam[:, 1] / np.where(np.abs(z) < 1e-9, 1e-9, z) + cy

    colour = np.zeros((size, size, 3), dtype=np.float64)
    zbuf = np.full((size, size), np.inf)

    # per-face shading
    normals = np.asarray(mesh.face_normals, dtype=np.float64)
    shade = 0.55 + 0.45 * np.clip(normals @ light, 0.0, 1.0)
    if vcol is not None:
        face_colour = vcol[faces].mean(axis=1)

    for fi in range(0, len(faces), max(1, face_stride)):
        tri = faces[fi]
        i0, i1, i2 = tri
        if z[i0] <= 0.02 or z[i1] <= 0.02 or z[i2] <= 0.02:
            continue
        xs = np.array([u[i0], u[i1], u[i2]])
        ys = np.array([v[i0], v[i1], v[i2]])
        x0, x1 = int(np.floor(xs.min())), int(np.ceil(xs.max()))
        y0, y1 = int(np.floor(ys.min())), int(np.ceil(ys.max()))
        if x1 < 0 or y1 < 0 or x0 >= size or y0 >= size:
            continue
        x0, x1 = max(x0, 0), min(x1, size - 1)
        y0, y1 = max(y0, 0), min(y1, size - 1)
        if x1 < x0 or y1 < y0:
            continue
        px, py = np.meshgrid(np.arange(x0, x1 + 1) + 0.5, np.arange(y0, y1 + 1) + 0.5)
        det = (ys[1] - ys[2]) * (xs[0] - xs[2]) + (xs[2] - xs[1]) * (ys[0] - ys[2])
        if abs(det) < 1e-9:
            continue
        w0 = ((ys[1] - ys[2]) * (px - xs[2]) + (xs[2] - xs[1]) * (py - ys[2])) / det
        w1 = ((ys[2] - ys[0]) * (px - xs[2]) + (xs[0] - xs[2]) * (py - ys[2])) / det
        w2 = 1.0 - w0 - w1
        inside = (w0 >= 0) & (w1 >= 0) & (w2 >= 0)
        if not inside.any():
            continue
        zz = w0 * z[i0] + w1 * z[i1] + w2 * z[i2]
        sub_z = zbuf[y0:y1 + 1, x0:x1 + 1]
        better = inside & (zz < sub_z)
        if not better.any():
            continue
        sub_z[better] = zz[better]
        if tex is None:
            texel = np.tile(face_colour[fi] * shade[fi], (int(better.sum()), 1))
        else:
            tu = (w0 * uv[i0, 0] + w1 * uv[i1, 0] + w2 * uv[i2, 0])[better]
            tv = (w0 * uv[i0, 1] + w1 * uv[i1, 1] + w2 * uv[i2, 1])[better]
            tx = np.clip((tu % 1.0) * (tex_w - 1), 0, tex_w - 1).astype(np.int64)
            ty = np.clip(((1.0 - (tv % 1.0)) * (tex_h - 1)), 0, tex_h - 1).astype(np.int64)
            texel = tex[ty, tx].astype(np.float64) * shade[fi]
        sub_c = colour[y0:y1 + 1, x0:x1 + 1]
        sub_c[better] = texel
    return np.clip(colour, 0, 255).astype(np.uint8), zbuf


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--mesh", required=True)
    ap.add_argument("--out", required=True)
    ap.add_argument("--views", default="0,90,180,270")
    ap.add_argument("--elev", type=float, default=12.0)
    ap.add_argument("--size", type=int, default=384)
    ap.add_argument("--zoom", type=float, default=1.0,
                    help="1.0 fits the bounding sphere; <1 zooms in")
    ap.add_argument("--face-stride", type=int, default=1,
                    help="render every Nth face for fast previews of large scenes")
    ap.add_argument("--title", default=None)
    args = ap.parse_args()

    parts = load(args.mesh)
    bounds = np.vstack([p[0].bounds for p in parts])
    center = bounds.mean(axis=0)
    radius = float(np.linalg.norm(bounds[1] - bounds[0]) / 2.0)
    f = args.size * 1.2
    fov_half = np.arctan((args.size / 2.0) / f)
    dist = radius / np.sin(fov_half) * args.zoom
    K = (f, f, (args.size - 1) / 2, (args.size - 1) / 2)
    light = np.array([0.35, 0.55, 0.76])
    light /= np.linalg.norm(light)

    azims = [float(s) for s in args.views.split(",")]
    n = len(azims)
    cols = min(n, 4)
    rows = (n + cols - 1) // cols
    head = 46 if args.title else 26
    w = cols * (args.size + PAD) + PAD
    h = head + rows * (args.size + LABEL + PAD) + PAD
    canvas = Image.new("RGB", (w, h), (16, 16, 18))
    draw = ImageDraw.Draw(canvas)
    if args.title:
        draw.text((PAD, 8), args.title, fill=(235, 235, 235), font=font(16))

    stats = []
    for idx, az in enumerate(azims):
        R, t = camera(az, args.elev, center, dist)
        # composite parts by depth so each keeps its own texture
        colour = np.zeros((args.size, args.size, 3), dtype=np.uint8)
        zbuf = np.full((args.size, args.size), np.inf)
        for mesh, uv, tex, vcol in parts:
            part_rgb, part_z = render(mesh, uv, tex, K, R, t, args.size, light,
                                      vcol, args.face_stride)
            nearer = part_z < zbuf
            colour[nearer] = part_rgb[nearer]
            zbuf[nearer] = part_z[nearer]
        rgb = colour
        coverage = float(np.isfinite(zbuf).mean())
        col, row = idx % cols, idx // cols
        x = PAD + col * (args.size + PAD)
        y = head + row * (args.size + LABEL + PAD)
        canvas.paste(Image.fromarray(rgb), (x, y))
        draw.rectangle([x - 1, y - 1, x + args.size, y + args.size], outline=(70, 70, 76))
        draw.text((x, y + args.size + 4),
                  "az %d deg   coverage %.0f%%" % (az, 100 * coverage),
                  fill=(200, 200, 200), font=font(13))
        stats.append({"azimuth_deg": az, "coverage": round(coverage, 4)})
        print("az", az, "coverage %.3f" % coverage, flush=True)

    out = Path(args.out)
    out.parent.mkdir(parents=True, exist_ok=True)
    canvas.save(out)
    (out.with_suffix(".json")).write_text(
        json.dumps({"mesh": str(args.mesh), "views": stats}, indent=2), encoding="utf-8")
    print("PREVIEW_DONE", out)


if __name__ == "__main__":
    main()
