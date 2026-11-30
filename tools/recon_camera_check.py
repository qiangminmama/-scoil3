"""Project a DUSt3R point cloud into its estimated cameras and render quick previews.

Answers "are the estimated cameras actually looking at the points?" which 3DGS
training metrics alone cannot, because a broken pose/point scale relationship can
still produce a blurry low-frequency fit.

  python tools/recon_camera_check.py --recon D:/AI/tmp/sv3d_576/recon \
      --views D:/AI/tmp/sv3d_576 --out D:/AI/tmp/sv3d_576/check
"""
import argparse
import json
from pathlib import Path

import numpy as np
from PIL import Image


def project(pts, P, f, pp, size):
    R, t = P[:3, :3], P[:3, 3]
    cam = (pts - t) @ R  # world -> cam (P is cam->world: X_cam = R^T (X_w - t))
    z = cam[:, 2]
    front = z > 1e-6
    u = np.full(len(pts), -1.0)
    v = np.full(len(pts), -1.0)
    u[front] = f * cam[front, 0] / z[front] + pp[0]
    v[front] = f * cam[front, 1] / z[front] + pp[1]
    h, w = size
    return u, v, z, front, (u >= 0) & (u < w) & (v >= 0) & (v < h) & front


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--recon", required=True)
    ap.add_argument("--views", required=True)
    ap.add_argument("--out", required=True)
    ap.add_argument("--frames", default="0,6,12,20")
    args = ap.parse_args()

    out = Path(args.out)
    out.mkdir(parents=True, exist_ok=True)
    cams = np.load(f"{args.recon}/cameras.npz", allow_pickle=True)
    pts_npz = np.load(f"{args.recon}/points.npz")
    pts = pts_npz["pts"].astype(np.float64)
    cols = pts_npz["cols"].astype(np.uint8)
    poses = cams["poses"].astype(np.float64)
    focals = cams["focals"].astype(np.float64).reshape(-1)
    pps = cams["pps"].astype(np.float64)
    sizes = cams["sizes"].astype(np.int64)
    names = [str(n) for n in cams["names"]]

    report = {"points": int(len(pts)), "views": []}
    for idx in [int(x) for x in args.frames.split(",") if x != ""]:
        f, pp, size = focals[idx], pps[idx], sizes[idx]
        u, v, z, front, inside = project(pts, poses[idx], f, pp, size)
        rec = {
            "frame": names[idx],
            "front_fraction": round(float(front.mean()), 3),
            "inside_fraction": round(float(inside.mean()), 3),
            "depth_p2": round(float(np.percentile(z[front], 2)), 4) if front.any() else None,
            "depth_p50": round(float(np.percentile(z[front], 50)), 4) if front.any() else None,
            "depth_p98": round(float(np.percentile(z[front], 98)), 4) if front.any() else None,
        }
        report["views"].append(rec)

        # z-buffered preview at half resolution
        h, w = int(size[0]), int(size[1])
        img = np.full((h, w, 3), 255, dtype=np.uint8)
        if inside.any():
            order = np.argsort(-z[inside])  # far first
            ui = u[inside][order].astype(np.int64)
            vi = v[inside][order].astype(np.int64)
            ci = cols[inside][order]
            for dy in (0,):
                for dx in (0,):
                    img[np.clip(vi + dy, 0, h - 1), np.clip(ui + dx, 0, w - 1)] = ci
        Image.fromarray(img).save(out / f"proj_{idx:02d}.png")

    (out / "camera_check.json").write_text(json.dumps(report, indent=2), encoding="utf-8")
    print(json.dumps(report, indent=2), flush=True)
    print("CHECK_DONE", flush=True)


if __name__ == "__main__":
    main()
