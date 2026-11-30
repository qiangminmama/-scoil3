"""Build a DUSt3R-compatible recon folder from SV3D-p's known orbit poses.

No feature matching or pose estimation: the camera for each frame is the one the
sampler was conditioned on (polar + azimuth). train_splat.py then fits Gaussians
with these fixed cameras.

Masks are 2D only: they set the initial point-ball radius and the training loss
weights.  No visual hull / mesh / MVS is built.

  python tools/known_pose_recon.py --frames C:/AI/tmp/sv3d_p_obj \
      --masks C:/AI/tmp/sv3d_p_obj_masks --out C:/AI/tmp/known_seed42_v2
"""
import argparse
import json
from pathlib import Path

import numpy as np
from PIL import Image


def orbit_angles(frames, elevation_deg, az_offset_deg, metrics_path=None):
    if metrics_path:
        p = Path(metrics_path)
        if p.is_file():
            m = json.loads(p.read_text(encoding="utf-8"))
            az = m.get("azimuthsDeg")
            pol = m.get("polarsDeg")
            if az and pol and len(az) == frames and len(pol) == frames:
                return (np.deg2rad(np.asarray(pol, dtype=np.float64)),
                        np.deg2rad(np.asarray(az, dtype=np.float64)))
    polar = np.full(frames, np.deg2rad(90.0 - elevation_deg))
    az = np.deg2rad((np.linspace(0, 360, frames + 1)[1:] + az_offset_deg) % 360)
    az = np.mod(az - az[-1], 2 * np.pi)
    az[:-1].sort()
    return polar, az


def cam_to_world(polar, az, radius):
    """Camera on a sphere looking at the origin; OpenCV axes (x right, y down, z forward)."""
    poses = []
    for p, a in zip(polar, az):
        c = radius * np.array([np.sin(p) * np.cos(a), np.cos(p), np.sin(p) * np.sin(a)])
        f = -c / np.linalg.norm(c)
        up = np.array([0.0, 1.0, 0.0])
        right = np.cross(f, up)
        n = np.linalg.norm(right)
        if n < 1e-8:  # looking from a pole: pick any perpendicular right vector
            right = np.array([1.0, 0.0, 0.0])
        else:
            right /= n
        down = np.cross(f, right)
        T = np.eye(4)
        T[:3, 0], T[:3, 1], T[:3, 2], T[:3, 3] = right, down, f, c
        poses.append(T)
    return np.stack(poses)


def load_masks(mask_dir, names, W, H):
    masks = []
    for name in names:
        p = Path(mask_dir) / name
        if not p.is_file():
            raise SystemExit(f"missing mask {p}")
        m = Image.open(p).convert("L")
        if m.size != (W, H):
            m = m.resize((W, H), Image.BILINEAR)
        masks.append(np.asarray(m, dtype=np.float32) / 255.0)
    return np.stack(masks)


def estimate_object_radius(masks, focals, pps, cam_radius):
    """Invert the pinhole projection at the origin: pixel radius -> world radius."""
    rs = []
    for m, f, pp in zip(masks, focals, pps):
        ys, xs = np.nonzero(m > 0.5)
        if len(xs) < 16:
            continue
        rho = np.sqrt((xs - pp[0]) ** 2 + (ys - pp[1]) ** 2)
        pix = float(np.percentile(rho, 98))
        rs.append(cam_radius * pix / float(f))
    if not rs:
        return 0.0
    return float(np.median(rs))


def sample_colors(pts, poses, focals, pps, masks, views_dir, names, W, H):
    n = len(pts)
    sums = np.zeros((n, 3), dtype=np.float64)
    counts = np.zeros(n, dtype=np.int32)
    hom = np.concatenate([pts.astype(np.float64), np.ones((n, 1))], axis=1)
    for i, name in enumerate(names):
        w2c = np.linalg.inv(poses[i])
        cam = hom @ w2c.T
        z = cam[:, 2]
        valid = z > 1e-4
        u = focals[i] * cam[:, 0] / np.maximum(z, 1e-6) + pps[i][0]
        v = focals[i] * cam[:, 1] / np.maximum(z, 1e-6) + pps[i][1]
        ui = np.round(u).astype(np.int64)
        vi = np.round(v).astype(np.int64)
        inb = valid & (ui >= 0) & (ui < W) & (vi >= 0) & (vi < H)
        ok = np.zeros(n, dtype=bool)
        ok[inb] = masks[i][vi[inb], ui[inb]] > 0.5
        if not ok.any():
            continue
        rgb = np.asarray(Image.open(Path(views_dir) / name).convert("RGB"), dtype=np.float64) / 255.0
        sums[ok] += rgb[vi[ok], ui[ok]]
        counts[ok] += 1
    cols = np.full((n, 3), 128.0, dtype=np.float64)
    has = counts > 0
    cols[has] = sums[has] / counts[has, None] * 255.0
    return np.clip(cols, 0, 255).astype(np.uint8)


def mask_centroids_radii(masks):
    cs, rs = [], []
    for m in masks:
        ys, xs = np.nonzero(m > 0.5)
        if len(xs) < 16:
            cs.append((m.shape[1] / 2.0, m.shape[0] / 2.0))
            rs.append(0.0)
            continue
        cx, cy = float(xs.mean()), float(ys.mean())
        r = float(np.sqrt(((xs - cx) ** 2 + (ys - cy) ** 2).mean()))
        cs.append((cx, cy))
        rs.append(r)
    return np.asarray(cs, dtype=np.float64), np.asarray(rs, dtype=np.float64)


def normalize_frames(src, names, masks, out_views, out_masks):
    """Stabilize the orbit: recenter on the silhouette centroid and rescale to the
    median silhouette radius.  SV3D does not lock the subject in frame, so without
    this every view pulls the Gaussians in a different direction."""
    cs, rs = mask_centroids_radii(masks)
    valid = rs > 1.0
    target_r = float(np.median(rs[valid]))
    H, W = masks.shape[1:]
    cx0, cy0 = W / 2.0, H / 2.0
    out_views.mkdir(parents=True, exist_ok=True)
    out_masks.mkdir(parents=True, exist_ok=True)
    scales = []
    for name, m, (cx, cy), r in zip(names, masks, cs, rs):
        s = target_r / r if r > 1.0 else 1.0
        scales.append(s)
        a = 1.0 / s
        c = cx - cx0 * a
        f = cy - cy0 * a
        coef = (a, 0.0, c, 0.0, a, f)
        img = Image.open(Path(src) / name).convert("RGB")
        img = img.transform((W, H), Image.AFFINE, coef,
                            resample=Image.BICUBIC, fillcolor=(255, 255, 255))
        img.save(out_views / name)
        mm = Image.fromarray(np.clip(m * 255.0, 0, 255).astype(np.uint8), mode="L")
        mm = mm.transform((W, H), Image.AFFINE, coef,
                          resample=Image.BILINEAR, fillcolor=0)
        mm.save(out_masks / name)
    return target_r, cs, rs, np.asarray(scales)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--frames", required=True)
    ap.add_argument("--out", required=True)
    ap.add_argument("--masks", default="", help="2D foreground masks, same names as frames")
    ap.add_argument("--metrics", default="", help="sampler metrics.json (exact angles)")
    ap.add_argument("--elevation", type=float, default=0.0)
    ap.add_argument("--az-offset", type=float, default=0.0)
    ap.add_argument("--radius", type=float, default=2.4)
    ap.add_argument("--fov", type=float, default=30.0)
    ap.add_argument("--points", type=int, default=150000)
    ap.add_argument("--init-radius", type=float, default=0.0,
                    help="0 = estimate from masks (falls back to 0.8 without masks)")
    ap.add_argument("--norm-frames", action="store_true",
                    help="recenter/rescale every frame to the median silhouette before training")
    ap.add_argument("--no-color-sample", action="store_true")
    args = ap.parse_args()

    src = Path(args.frames)
    names = sorted(p.name for p in src.glob("frame_*.png") if p.name[6:8].isdigit())
    if not names:
        raise SystemExit(f"no frames in {src}")
    W, H = Image.open(src / names[0]).size
    F = len(names)

    out = Path(args.out)
    out.mkdir(parents=True, exist_ok=True)

    polar, az = orbit_angles(F, args.elevation, args.az_offset, args.metrics)
    poses = cam_to_world(polar, az, args.radius)
    focal = 0.5 * W / np.tan(np.deg2rad(args.fov) / 2)
    focals = np.full(F, focal, dtype=np.float64)
    pps = np.tile([W / 2, H / 2], (F, 1)).astype(np.float64)

    masks = None
    framing = {}
    sample_dir = src
    if args.masks:
        masks = load_masks(args.masks, names, W, H)
        if args.norm_frames:
            sample_dir = out / "views_norm"
            target_r, cs, rs, scales = normalize_frames(
                src, names, masks, sample_dir, out / "masks_norm")
            masks = load_masks(out / "masks_norm", names, W, H)
            framing = {
                "normalized": True,
                "targetRmsPx": round(target_r, 2),
                "centroidX": [round(float(v), 1) for v in cs[:, 0]],
                "centroidY": [round(float(v), 1) for v in cs[:, 1]],
                "rmsPx": [round(float(v), 1) for v in rs],
                "scale": [round(float(v), 3) for v in scales],
            }
        r_obj = estimate_object_radius(masks, focals, pps, args.radius)
    else:
        r_obj = 0.0
    init_radius = args.init_radius if args.init_radius > 0 else (1.02 * r_obj if r_obj > 0 else 0.8)

    np.savez(out / "cameras.npz",
             poses=poses.astype(np.float64),
             focals=focals,
             pps=pps,
             sizes=np.tile([H, W], (F, 1)).astype(np.int64),
             names=np.array(names))

    rng = np.random.default_rng(0)
    d = rng.normal(size=(args.points, 3))
    d /= np.linalg.norm(d, axis=1, keepdims=True)
    r = init_radius * np.cbrt(rng.uniform(0, 1, size=(args.points, 1)))
    pts = (d * r).astype(np.float32)
    if masks is not None and not args.no_color_sample:
        cols = sample_colors(pts, poses, focals, pps, masks, sample_dir, names, W, H)
    else:
        cols = np.full((args.points, 3), 128, dtype=np.uint8)
    np.savez(out / "points.npz", pts=pts, cols=cols)

    meta = {
        "frames": F, "size": [W, H], "focal": round(float(focal), 2),
        "radius": args.radius, "fov": args.fov,
        "estimatedObjectRadius": round(r_obj, 4),
        "initRadius": round(init_radius, 4),
        "points": args.points, "masked": masks is not None,
        "colorSampled": bool(masks is not None and not args.no_color_sample),
        "azimuthsDeg": [round(float(np.rad2deg(a)) % 360.0, 2) for a in az],
        "polarsDeg": [round(float(np.rad2deg(p)) % 360.0, 2) for p in polar],
        "elevation": args.elevation, "azOffset": args.az_offset,
        "framing": framing,
        "viewsDir": str(sample_dir), "masksDir": str(out / "masks_norm") if framing else args.masks,
    }
    (out / "recon.json").write_text(json.dumps(meta, ensure_ascii=False, indent=2), encoding="utf-8")
    print(json.dumps(meta, ensure_ascii=False))
    print("KNOWN_POSE_DONE")


if __name__ == "__main__":
    main()
