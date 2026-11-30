#!/usr/bin/env python3
"""Build cameras.npz/points.npz for the splat trainer straight from rings.json.

The COLMAP text round-trip loses images and our model has no 3D points, so the
camera geometry is recomputed with the same math poses_to_colmap uses, and the
splat is seeded from the OpenMVS dense cloud instead.
"""
import argparse
import json
import math
from pathlib import Path

import numpy as np
import trimesh


def rot_to_quat(R):
    t = np.trace(R)
    if t > 0:
        s = math.sqrt(t + 1.0) * 2
        q = [0.25 * s, (R[2, 1] - R[1, 2]) / s, (R[0, 2] - R[2, 0]) / s, (R[1, 0] - R[0, 1]) / s]
    elif R[0, 0] > R[1, 1] and R[0, 0] > R[2, 2]:
        s = math.sqrt(1.0 + R[0, 0] - R[1, 1] - R[2, 2]) * 2
        q = [(R[2, 1] - R[1, 2]) / s, 0.25 * s, (R[0, 1] + R[1, 0]) / s, (R[0, 2] + R[2, 0]) / s]
    elif R[1, 1] > R[2, 2]:
        s = math.sqrt(1.0 + R[1, 1] - R[0, 0] - R[2, 2]) * 2
        q = [(R[0, 2] - R[2, 0]) / s, (R[0, 1] + R[1, 0]) / s, 0.25 * s, (R[1, 2] + R[2, 1]) / s]
    else:
        s = math.sqrt(1.0 + R[2, 2] - R[0, 0] - R[1, 1]) * 2
        q = [(R[1, 0] - R[0, 1]) / s, (R[0, 2] + R[2, 0]) / s, (R[1, 2] + R[2, 1]) / s, 0.25 * s]
    q = np.array(q)
    return q / np.linalg.norm(q)


def look_at(eye, target, up=np.array([0.0, 1.0, 0.0])):
    fwd = target - eye
    fwd /= np.linalg.norm(fwd)
    right = np.cross(fwd, up)
    if np.linalg.norm(right) < 1e-8:
        right = np.cross(fwd, np.array([1.0, 0.0, 0.0]))
    right /= np.linalg.norm(right)
    down = np.cross(fwd, right)
    return np.stack([right, down, fwd], axis=0)      # world -> camera


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--views", required=True)
    ap.add_argument("--dense", required=True)
    ap.add_argument("--out", required=True)
    ap.add_argument("--radius", type=float, default=2.6)
    ap.add_argument("--fov", type=float, default=35.0)
    args = ap.parse_args()

    views = Path(args.views)
    meta = json.loads((views / "rings.json").read_text(encoding="utf-8"))
    entries = []
    for ring in meta["rings"]:
        elev = math.radians(ring["elevationDeg"])
        for name, az_deg in zip(ring["files"], ring["azimuthsDeg"]):
            entries.append((name, math.radians(az_deg), elev))

    from PIL import Image
    W, H = Image.open(views / entries[0][0]).size
    f = 0.5 * W / math.tan(math.radians(args.fov) / 2)

    poses, focals, pps, sizes, names = [], [], [], [], []
    for name, az, elev in entries:
        eye = args.radius * np.array([math.sin(elev) * math.cos(az),
                                      math.cos(elev),
                                      math.sin(elev) * math.sin(az)])
        R = look_at(eye, np.zeros(3))        # world -> camera
        c2w = np.eye(4, dtype=np.float32)
        c2w[:3, :3] = R.T
        c2w[:3, 3] = eye
        poses.append(c2w)
        focals.append(f)
        pps.append([W / 2, H / 2])
        sizes.append([H, W])
        names.append(name)

    m = trimesh.load(args.dense, process=False)
    pts = np.asarray(m.vertices, dtype=np.float32)
    cols4 = getattr(m, "colors", None)
    if cols4 is None:
        cols = np.full((len(pts), 3), 160.0, np.float32)
    else:
        cols = np.asarray(cols4, dtype=np.float32)[:, :3]

    out = Path(args.out)
    (out / "train").mkdir(parents=True, exist_ok=True)
    np.savez(out / "train" / "cameras.npz",
             poses=np.stack(poses), focals=np.asarray(focals, np.float32),
             pps=np.asarray(pps, np.float32), sizes=np.asarray(sizes, np.int32),
             names=np.array(names))
    np.savez(out / "train" / "points.npz", pts=pts, cols=cols)
    print(json.dumps({"views": len(names), "points": int(len(pts)),
                      "w": W, "h": H, "focal": round(f, 2), "out": str(out / "train")}))
    print("CAMERAS_FROM_POSES_DONE")


if __name__ == "__main__":
    main()
