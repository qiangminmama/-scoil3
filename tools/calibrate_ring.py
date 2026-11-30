"""Calibrate a known ring of views from silhouettes (visual-hull IoU search).

When SfM fails (synthetic white-background renders) the cameras can still be
recovered from the masks: the object is assumed centred on a ring whose radius
normalises the object to 1, and the only unknown that changes *perspective* is
the focal length.  For each candidate focal / elevation / azimuth offset we carve
a voxel hull from the silhouettes and score how well it reprojects.

  python tools/calibrate_ring.py --frames DIR --out DIR
"""
import argparse
import glob
import json
from pathlib import Path

import numpy as np
from PIL import Image


def object_mask(rgb: np.ndarray, thresh: float = 35.0) -> np.ndarray:
    im = rgb.astype(np.float32)
    border = np.concatenate([
        im[:8].reshape(-1, 3), im[-8:].reshape(-1, 3),
        im[:, :8].reshape(-1, 3), im[:, -8:].reshape(-1, 3),
    ])
    bg = np.median(border, axis=0)
    return np.linalg.norm(im - bg, axis=2) > thresh


def look_at(eye, target=np.zeros(3), up=np.array([0.0, 1.0, 0.0])):
    f = target - eye
    f /= max(np.linalg.norm(f), 1e-8)
    right = np.cross(f, up)
    right /= max(np.linalg.norm(right), 1e-8)
    up2 = np.cross(right, f)
    m = np.eye(4)
    m[:3, 0], m[:3, 1], m[:3, 2], m[:3, 3] = right, up2, f, eye
    return m


def ring_poses(n, distance, elev_deg, az_offset_deg):
    elev = np.deg2rad(elev_deg)
    poses = []
    for i in range(n):
        az = np.deg2rad((az_offset_deg + 360.0 * i / n) % 360.0)
        eye = distance * np.array([np.cos(az) * np.cos(elev), np.sin(elev), np.cos(elev) * np.sin(az)])
        poses.append(look_at(eye))
    return np.stack(poses)


def carve_and_score(masks, poses, focal, W, H, grid=96, extent=1.35):
    """Voxel visual hull + mean IoU after reprojection."""
    n = len(masks)
    lin = np.linspace(-extent, extent, grid)
    gx, gy, gz = np.meshgrid(lin, lin, lin, indexing="ij")
    pts = np.stack([gx.ravel(), gy.ravel(), gz.ravel()], 1)

    keep = np.ones(len(pts), bool)
    proj = np.zeros((n, len(pts), 2), np.float64)
    for i in range(n):
        c2w = poses[i]
        cam = (pts - c2w[:3, 3]) @ c2w[:3, :3]
        z = cam[:, 2]
        with np.errstate(divide="ignore", invalid="ignore"):
            u = focal * cam[:, 0] / z + W / 2
            v = focal * cam[:, 1] / z + H / 2
        proj[i] = np.stack([u, v], 1)
        vi = np.clip(np.round(v).astype(int), 0, H - 1)
        ui = np.clip(np.round(u).astype(int), 0, W - 1)
        inside = (z > 0) & masks[i][vi, ui]
        keep &= inside
        if not keep.any():
            break

    if not keep.any():
        return 0.0, 0

    ious = []
    hull_pts = proj[:, keep]
    for i in range(n):
        canvas = np.zeros((H, W), bool)
        u = np.clip(np.round(hull_pts[i, :, 0]).astype(int), 0, W - 1)
        v = np.clip(np.round(hull_pts[i, :, 1]).astype(int), 0, H - 1)
        canvas[v, u] = True
        inter = (canvas & masks[i]).sum()
        union = (canvas | masks[i]).sum()
        ious.append(inter / max(union, 1))
    return float(np.mean(ious)), int(keep.sum())


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--frames", required=True)
    ap.add_argument("--out", required=True)
    ap.add_argument("--distance", type=float, default=2.5, help="fixes the overall scale")
    ap.add_argument("--focal-min", type=float, default=420.0)
    ap.add_argument("--focal-max", type=float, default=1100.0)
    ap.add_argument("--focal-steps", type=int, default=15)
    ap.add_argument("--grid", type=int, default=96)
    ap.add_argument("--subsample", type=int, default=0,
                    help="use every k-th view during the search (0 = all)")
    ap.add_argument("--elevations", default="-10,0,10")
    ap.add_argument("--az-offsets", default="0,5.7,11.4,17.1")
    args = ap.parse_args()

    files = sorted(glob.glob(str(Path(args.frames) / "frame_*.png")))
    imgs = [np.asarray(Image.open(f).convert("RGB")) for f in files]
    masks = [object_mask(im) for im in imgs]
    H, W = imgs[0].shape[:2]
    n = len(imgs)

    step = args.subsample if args.subsample and args.subsample > 1 else 1
    sub_idx = list(range(0, n, step))
    m_sub = [masks[i] for i in sub_idx]

    elevations = [float(x) for x in args.elevations.split(",")]
    offsets = [float(x) for x in args.az_offsets.split(",")]
    focals = np.linspace(args.focal_min, args.focal_max, args.focal_steps)

    best = None
    trials = []
    for elev in elevations:
        for off in offsets:
            poses = ring_poses(n, args.distance, elev, off)
            poses_sub = poses[sub_idx]
            for focal in focals:
                iou, npts = carve_and_score(m_sub, poses_sub, float(focal), W, H, grid=args.grid)
                trials.append({"elev": elev, "azOffset": off, "focal": round(float(focal), 1),
                               "iou": round(iou, 4), "hullVoxels": npts})
                if best is None or iou > best["iou"]:
                    best = {"elev": elev, "azOffset": off, "focal": float(focal), "iou": iou,
                            "hullVoxels": npts}
        print(f"elev={elev} best so far {best['focal']:.0f} iou={best['iou']:.3f}", flush=True)

    out = Path(args.out)
    out.mkdir(parents=True, exist_ok=True)
    (out / "calibration.json").write_text(
        json.dumps({"best": best, "trials": trials, "distance": args.distance,
                    "size": [W, H]}, indent=2), encoding="utf-8")
    print(json.dumps({"best": best}))
    print("CALIBRATE_DONE")


if __name__ == "__main__":
    main()
