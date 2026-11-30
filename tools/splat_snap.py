"""Fast CPU point-splat preview of a Gaussian PLY (diagnostic only).

Renders orthographic views with a z-buffer so we can judge whether the trained
geometry is coherent before involving the browser. Not a substitute for the
real Gaussian rasteriser: every splat is drawn as a small disc of the mean
colour.

  python tools/splat_snap.py --ply splat.ply --out snap.png
"""
import argparse
import math
from pathlib import Path

import numpy as np
from PIL import Image, ImageDraw

SH_C0 = 0.28209479177387814


def load_ply(path):
    raw = Path(path).read_bytes()
    end = raw.find(b"end_header\n") + len(b"end_header\n")
    header = raw[:end].decode("ascii", "replace")
    n = int([l for l in header.splitlines() if l.startswith("element vertex")][0].split()[-1])
    props = [l.split()[-1] for l in header.splitlines() if l.startswith("property float")]
    a = np.frombuffer(raw[end:end + n * len(props) * 4], dtype="<f4").reshape(n, len(props))
    return {p: a[:, i].astype(np.float64) for i, p in enumerate(props)}


def rot(yaw, pitch):
    cy, sy = math.cos(yaw), math.sin(yaw)
    cp, sp = math.cos(pitch), math.sin(pitch)
    ry = np.array([[cy, 0, sy], [0, 1, 0], [-sy, 0, cy]])
    rx = np.array([[1, 0, 0], [0, cp, -sp], [0, sp, cp]])
    return rx @ ry


def render(xyz, rgb, alpha, size, yaw, pitch, radius=2, bg=(7, 9, 13)):
    p = (rot(yaw, pitch) @ (xyz - xyz.mean(0)).T).T
    lo = np.percentile(p[:, :2], 0.5, axis=0)
    hi = np.percentile(p[:, :2], 99.5, axis=0)
    span = max(hi[0] - lo[0], hi[1] - lo[1], 1e-6) * 1.08
    mid = (lo + hi) / 2
    uv = (p[:, :2] - mid) / span * (size - 1) + (size - 1) / 2
    depth = p[:, 2]

    order = np.argsort(-depth)  # far first, near overwrite
    u = np.round(uv[order, 0]).astype(np.int64)
    v = np.round(uv[order, 1]).astype(np.int64)
    col = np.clip(rgb[order], 0, 1)
    a = np.clip(alpha[order], 0, 1)

    img = np.zeros((size, size, 3), dtype=np.float64)
    img[:] = np.array(bg, dtype=np.float64) / 255.0

    offs = [(dx, dy) for dy in range(-radius, radius + 1) for dx in range(-radius, radius + 1)
            if dx * dx + dy * dy <= radius * radius + 0.1]
    for dx, dy in offs:
        uu = u + dx
        vv = v + dy
        ok = (uu >= 0) & (uu < size) & (vv >= 0) & (vv < size)
        img[vv[ok], uu[ok]] = img[vv[ok], uu[ok]] * (1 - a[ok, None]) + col[ok] * a[ok, None]
    return (np.clip(img, 0, 1) * 255).astype(np.uint8)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--ply", required=True)
    ap.add_argument("--out", required=True)
    ap.add_argument("--size", type=int, default=460)
    ap.add_argument("--radius", type=int, default=2)
    ap.add_argument("--min-value", type=float, default=0.0)
    ap.add_argument("--max-value", type=float, default=1.01)
    ap.add_argument("--min-opacity", type=float, default=0.0)
    ap.add_argument("--max-radius", type=float, default=1e9)
    args = ap.parse_args()

    d = load_ply(args.ply)
    xyz = np.stack([d["x"], d["y"], d["z"]], 1)
    rgb = np.clip(np.stack([d["f_dc_0"], d["f_dc_1"], d["f_dc_2"]], 1) * SH_C0 + 0.5, 0, 1)
    alpha = 1.0 / (1.0 + np.exp(-d["opacity"]))
    r = np.linalg.norm(xyz - np.median(xyz, 0), axis=1)
    val = rgb.max(1)
    keep = (val >= args.min_value) & (val <= args.max_value) & (alpha >= args.min_opacity) & (r <= args.max_radius)
    print("points", len(xyz), "kept", int(keep.sum()), "of radius p50/p90",
          np.round(np.percentile(r, [50, 90]), 3))
    xyz, rgb, alpha = xyz[keep], rgb[keep], alpha[keep]

    views = [("front", 0, 0), ("right", math.pi / 2, 0), ("back", math.pi, 0),
             ("left", -math.pi / 2, 0), ("top", 0, math.pi / 2), ("iso", math.pi / 5, 0.5)]
    tiles = []
    for name, yaw, pitch in views:
        img = render(xyz, rgb, alpha, args.size, yaw, pitch, args.radius)
        tile = Image.fromarray(img)
        ImageDraw.Draw(tile).text((8, 6), name, fill=(120, 220, 255))
        tiles.append(tile)

    cols = 3
    rows = (len(tiles) + cols - 1) // cols
    sheet = Image.new("RGB", (cols * args.size, rows * args.size), (7, 9, 13))
    for i, t in enumerate(tiles):
        sheet.paste(t, ((i % cols) * args.size, (i // cols) * args.size))
    sheet.save(args.out)
    print("SNAP", args.out)


if __name__ == "__main__":
    main()
