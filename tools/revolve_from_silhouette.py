"""Build a rotationally symmetric object from one photograph.

A stone lantern is (nearly) a body of revolution, so a single front view is
enough to build a surface that holds up from any angle: take the silhouette,
read its width per row, and revolve that profile.  Texture comes from the same
photo by orthographic projection, which makes the front view match the
photograph exactly and wraps continuously around the back.

This is a symmetry assumption, not a reconstruction: anything on the hidden
side is the front side carried around.  Say so wherever the asset is shown.

  python tools/revolve_from_silhouette.py --image view_00.png \
      --bbox 230 40 560 941 --out lantern.glb --mask-out mask.png
"""
import argparse
import json
from pathlib import Path

import cv2
import numpy as np
import trimesh
from PIL import Image
from trimesh.visual import TextureVisuals
from trimesh.visual.material import PBRMaterial


def segment(img_bgr, bbox):
    """GrabCut inside bbox, then keep the largest blob."""
    x0, y0, x1, y1 = bbox
    mask = np.zeros(img_bgr.shape[:2], np.uint8)
    rect = (x0, y0, x1 - x0, y1 - y0)
    bgd, fgd = np.zeros((1, 65), np.float64), np.zeros((1, 65), np.float64)
    cv2.grabCut(img_bgr, mask, rect, bgd, fgd, 6, cv2.GC_INIT_WITH_RECT)
    binary = np.where((mask == cv2.GC_FGD) | (mask == cv2.GC_PR_FGD), 255, 0).astype(np.uint8)
    binary = cv2.morphologyEx(binary, cv2.MORPH_CLOSE, np.ones((9, 9), np.uint8))
    binary = cv2.morphologyEx(binary, cv2.MORPH_OPEN, np.ones((5, 5), np.uint8))
    n, labels, stats, _ = cv2.connectedComponentsWithStats(binary, 8)
    if n <= 1:
        return binary > 0
    idx = 1 + int(np.argmax(stats[1:, cv2.CC_STAT_AREA]))
    return labels == idx


def profile(mask, bbox, smooth=21):
    """Per-row centre and radius, using the run of mask that contains the body."""
    x0, y0, x1, y1 = bbox
    all_x = np.flatnonzero(mask[y0:y1, :].any(axis=0))
    if all_x.size == 0:
        raise SystemExit("empty mask; check --bbox")
    axis_x = int(np.median(np.flatnonzero(mask[y0:y1, :]) % mask.shape[1]))
    rows = []
    for y in range(y0, y1):
        xs = np.flatnonzero(mask[y, :])
        if xs.size < 8:
            rows.append((y, None, None))
            continue
        # split into runs and keep the one on the body axis; bamboo leaves and
        # the neighbouring post show up as separate runs and would inflate r
        breaks = np.flatnonzero(np.diff(xs) > 1)
        starts = np.r_[0, breaks + 1]
        ends = np.r_[breaks, xs.size - 1]
        runs = [(xs[s], xs[e]) for s, e in zip(starts, ends)]
        chosen = None
        for a, b in runs:
            if a - 6 <= axis_x <= b + 6:
                chosen = (a, b)
                break
        if chosen is None:
            chosen = max(runs, key=lambda r: r[1] - r[0])
        left, right = chosen
        rows.append((y, (left + right) / 2.0, (right - left) / 2.0))
    ys = np.array([r[0] for r in rows if r[1] is not None])
    cs = np.array([r[1] for r in rows if r[1] is not None])
    rs = np.array([r[2] for r in rows if r[1] is not None])
    if ys.size < 10:
        raise SystemExit("silhouette too thin; check --bbox")
    from scipy.ndimage import median_filter
    win = int(smooth)
    c_s = median_filter(cs, size=win, mode="nearest")
    r_s = median_filter(rs, size=win, mode="nearest")
    r_s = cv2.GaussianBlur(r_s.astype(np.float32).reshape(-1, 1), (1, 1), 1.2).ravel()
    return ys, c_s, np.maximum(r_s, 1.0)


def build(ys, cs, rs, width, height, segments=96):
    """Revolve the profile.  Returns (vertices, faces, uvs)."""
    rows = len(ys)
    verts = np.zeros((rows * segments, 3), dtype=np.float64)
    uvs = np.zeros((rows * segments, 2), dtype=np.float64)
    for i, (y, cx, r) in enumerate(zip(ys, cs, rs)):
        for j in range(segments):
            a = 2.0 * np.pi * j / segments
            s, c = np.sin(a), np.cos(a)
            verts[i * segments + j] = [cx + r * s, -y, r * c]
            # orthographic front projection: x_src = cx + r*sin(a)
            uvs[i * segments + j] = [(cx + r * s) / width, 1.0 - y / height]

    faces = []
    for i in range(rows - 1):
        for j in range(segments):
            j2 = (j + 1) % segments
            a = i * segments + j
            b = i * segments + j2
            c = (i + 1) * segments + j
            d = (i + 1) * segments + j2
            faces.append([a, c, b])
            faces.append([b, c, d])
    faces = np.asarray(faces, dtype=np.int64)

    # caps: close the top and the bottom with a fan around the profile centre
    extra_v, extra_uv, extra_f = [], [], []
    for row, flip in ((0, True), (rows - 1, False)):
        y, cx, r = ys[row], cs[row], rs[row]
        base = len(verts) + len(extra_v)
        centre = np.array([cx, -y, 0.0])
        extra_v.append(centre)
        extra_uv.append([cx / width, 1.0 - y / height])
        for j in range(segments):
            a = 2.0 * np.pi * j / segments
            extra_v.append([cx + r * np.sin(a), -y, r * np.cos(a)])
            extra_uv.append([(cx + r * np.sin(a)) / width, 1.0 - y / height])
        for j in range(segments):
            j2 = (j + 1) % segments
            tri = [base, base + 1 + j, base + 1 + j2]
            extra_f.append(tri if flip else tri[::-1])
    all_v = np.vstack([verts, np.asarray(extra_v)])
    all_uv = np.vstack([uvs, np.asarray(extra_uv)])
    all_f = np.vstack([faces, np.asarray(extra_f, dtype=np.int64)])
    return all_v, all_f, all_uv


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--image", required=True)
    ap.add_argument("--bbox", nargs=4, type=int, required=True,
                    metavar=("X0", "Y0", "X1", "Y1"))
    ap.add_argument("--segments", type=int, default=96)
    ap.add_argument("--smooth", type=int, default=21, help="median window on the profile")
    ap.add_argument("--out", required=True)
    ap.add_argument("--mask-out", default=None)
    ap.add_argument("--report", default=None)
    args = ap.parse_args()

    src = Image.open(args.image).convert("RGB")
    width, height = src.size
    bgr = cv2.cvtColor(np.asarray(src), cv2.COLOR_RGB2BGR)
    mask = segment(bgr, args.bbox)
    if args.mask_out:
        preview = np.asarray(src).copy()
        preview[~mask] = (preview[~mask] * 0.25).astype(np.uint8)
        Image.fromarray(preview).save(args.mask_out)

    ys, cs, rs = profile(mask, args.bbox, args.smooth)
    verts, faces, uvs = build(ys, cs, rs, width, height, args.segments)

    mesh = trimesh.Trimesh(vertices=verts, faces=faces, process=False)
    mesh.visual = TextureVisuals(
        uv=uvs,
        material=PBRMaterial(baseColorTexture=src, baseColorFactor=[255, 255, 255, 255],
                             metallicFactor=0.0, roughnessFactor=0.92),
    )
    out = Path(args.out)
    out.parent.mkdir(parents=True, exist_ok=True)
    out.write_bytes(mesh.export(file_type="glb"))

    report = {
        "image": str(args.image),
        "bbox": args.bbox,
        "rows": int(len(ys)),
        "segments": args.segments,
        "faces": int(len(faces)),
        "verts": int(len(verts)),
        "maxRadiusPx": round(float(rs.max()), 1),
        "minRadiusPx": round(float(rs.min()), 1),
        "heightPx": int(ys[-1] - ys[0]),
        "watertight": bool(mesh.is_watertight),
        "note": "revolved silhouette: symmetric approximation of the front view, "
                "not a reconstruction of the hidden side",
    }
    if args.report:
        Path(args.report).write_text(json.dumps(report, indent=2), encoding="utf-8")
    print("REVOLVE_DONE", json.dumps(report))


if __name__ == "__main__":
    main()
