"""Prepare an SV3D-P ring (21 frames, 360 deg, white background) for 3DGS.

No DUSt3R involved: the azimuths are known, the background is white, so we
  * build the 21 cameras analytically (ring at azimuth i*360/21, given elevation)
  * recover the focal length from the silhouette size (scale/distance degeneracy
    makes this self-consistent)
  * back-project masked pixels onto a unit sphere centred at the origin to get
    initial points that sit only on the object

  python tools/prep_ring.py --frames DIR --out DIR [--elev 0] [--distance 2.5]
"""
import argparse
import glob
import json
from pathlib import Path

import numpy as np
from PIL import Image


def look_at(eye, target, up=np.array([0.0, 1.0, 0.0])):
    f = target - eye
    f /= max(np.linalg.norm(f), 1e-8)
    right = np.cross(f, up)
    right /= max(np.linalg.norm(right), 1e-8)
    up2 = np.cross(right, f)
    m = np.eye(4)
    m[:3, 0], m[:3, 1], m[:3, 2], m[:3, 3] = right, up2, f, eye
    return m


def object_mask(rgb: np.ndarray, thresh: float = 35.0) -> np.ndarray:
    """Foreground mask for a photographed-on-white subject.

    The background here is a warm off-white with a slight gradient, so a fixed
    "not pure white" test fails.  Take the median border colour as the
    background reference and keep pixels that differ from it.
    """
    im = rgb.astype(np.float32)
    border = np.concatenate([
        im[:8].reshape(-1, 3), im[-8:].reshape(-1, 3),
        im[:, :8].reshape(-1, 3), im[:, -8:].reshape(-1, 3),
    ])
    bg = np.median(border, axis=0)
    return np.linalg.norm(im - bg, axis=2) > thresh


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--frames", required=True)
    ap.add_argument("--out", required=True)
    ap.add_argument("--distance", type=float, default=0.0,
                    help="<=0 derives the distance from the silhouette using the fov")
    ap.add_argument("--fov-deg", type=float, default=33.8,
                    help="camera field of view; SV3D renders at 33.8 deg (paper + supplement)")
    ap.add_argument("--elev", type=float, default=0.0, help="ring elevation in degrees")
    ap.add_argument("--azim-start", type=float, default=0.0,
                    help="only used with --azim-mode linear")
    ap.add_argument("--azim-mode", choices=["sv3d", "linear"], default="linear")
    ap.add_argument("--angles", required=True,
                    help="metrics.json written by the sampler; supplies azimuthsDeg/polarsDeg "
                         "per frame. The trainer never re-derives angles.")
    ap.add_argument("--max-points", type=int, default=150000)
    args = ap.parse_args()

    files = sorted(glob.glob(str(Path(args.frames) / "frame_*.png")))
    n = len(files)
    if n < 6:
        raise SystemExit(f"need at least 6 frames, found {n}")

    imgs = [np.asarray(Image.open(f).convert("RGB")) for f in files]
    H, W = imgs[0].shape[:2]
    masks = [object_mask(im) for im in imgs]

    heights = []
    for m in masks:
        rows = np.where(m.any(axis=1))[0]
        if len(rows):
            heights.append(rows[-1] - rows[0] + 1)
    h_px = float(np.median(heights)) if heights else 0.6 * H
    # SV3D renders with a fixed 33.8 deg fov and picks the distance so the object
    # fills the frame; with the object normalised to radius 1 that fixes both the
    # focal length and the camera distance (2*f/h = 2*tan(fov/2)).
    focal = 0.5 * H / np.tan(np.deg2rad(args.fov_deg) / 2)
    if args.distance and args.distance > 0:
        distance = args.distance
    else:
        ratio = 2.0 * focal / max(h_px, 1.0)      # projected diameter of a unit sphere
        distance = float(np.sqrt(ratio ** 2 + 1.0))
    print(f"frames={n} size={W}x{H} object height={h_px:.0f}px fov={args.fov_deg} "
          f"-> focal={focal:.1f} distance={distance:.3f}", flush=True)

    elev = np.deg2rad(args.elev)
    # Angles come from the sampler's metrics.json, in frame order.  No formula and
    # no hard-coded ring: the sampling args (elevation, az-offset) decide them.
    angles = json.loads(Path(args.angles).read_text(encoding="utf-8"))
    az_degs = angles.get("azimuthsDeg")
    polars = angles.get("polarsDeg")
    if not az_degs or len(az_degs) != n:
        raise SystemExit(f"{args.angles} has no usable azimuthsDeg for {n} frames")
    if polars and len(polars) != n:
        raise SystemExit(f"{args.angles} polarsDeg length {len(polars)} != {n}")
    if polars:
        elevs = [90.0 - p for p in polars]
    else:
        elevs = [args.elev] * n
    print("frame angles (deg):", [(round(a, 1), round(e, 1)) for a, e in zip(az_degs[:4], elevs[:4])],
          "...", f"({n} frames)", flush=True)

    poses = []
    for az_deg, el_deg in zip(az_degs, elevs):
        az = np.deg2rad((az_deg + args.azim_start) % 360.0)
        el = np.deg2rad(el_deg)
        eye = distance * np.array([np.cos(az) * np.cos(el), np.sin(el), np.cos(el) * np.sin(az)])
        poses.append(look_at(eye, np.zeros(3)))
    poses = np.stack(poses).astype(np.float32)

    focals = np.full(n, focal, dtype=np.float32)
    pps = np.tile(np.array([[W / 2, H / 2]], np.float32), (n, 1))
    sizes = np.tile(np.array([[H, W]], np.int32), (n, 1))
    names = np.array([Path(f).name for f in files])

    # ---- back-project masked pixels onto the unit sphere ----
    ys, xs = np.mgrid[0:H, 0:W]
    pix = np.stack([xs.ravel(), ys.ravel()], 1).astype(np.float64)
    pts_all, col_all = [], []
    rng = np.random.default_rng(0)
    per_view = max(args.max_points // n, 1000)
    for i, (im, mask) in enumerate(zip(imgs, masks)):
        c2w = poses[i].astype(np.float64)
        ray_cam = np.stack([(pix[:, 0] - W / 2) / focal, (pix[:, 1] - H / 2) / focal, np.ones(len(pix))], 1)
        ray_world = (c2w[:3, :3] @ ray_cam.T).T
        ray_world /= np.linalg.norm(ray_world, axis=1, keepdims=True)
        origin = c2w[:3, 3]
        # intersect with unit sphere centred at 0: |o + t d|^2 = 1
        b = 2 * (radius := ray_world @ origin)
        c = origin @ origin - 1.0
        disc = b * b - 4 * c
        valid = disc > 0
        t = np.where(valid, (-b - np.sqrt(np.maximum(disc, 0))) / 2, np.nan)
        pts = origin + t[:, None] * ray_world
        fg = mask.ravel() & valid & np.isfinite(t)
        idx = np.where(fg)[0]
        if len(idx) > per_view:
            idx = rng.choice(idx, per_view, replace=False)
        pts_all.append(pts[idx])
        col_all.append(im.reshape(-1, 3)[idx])

    pts = np.concatenate(pts_all).astype(np.float32)
    cols = np.concatenate(col_all).astype(np.uint8)
    print(f"init points: {len(pts)} from {n} masked views", flush=True)

    out = Path(args.out)
    out.mkdir(parents=True, exist_ok=True)
    np.savez(out / "cameras.npz", poses=poses, focals=focals, pps=pps, sizes=sizes, names=names)
    np.savez(out / "points.npz", pts=pts, cols=cols)
    np.savez(out / "masks.npz", **{f"m{i:02d}": m for i, m in enumerate(masks)})
    meta = {"frames": n, "size": [W, H], "focal": round(focal, 2), "distance": args.distance,
            "elevDeg": args.elev, "azimStart": args.azim_start,
            "objectHeightPx": h_px, "initPoints": int(len(pts))}
    (out / "prep.json").write_text(json.dumps(meta, indent=2), encoding="utf-8")
    print(json.dumps(meta))
    print("PREP_DONE")


if __name__ == "__main__":
    main()
