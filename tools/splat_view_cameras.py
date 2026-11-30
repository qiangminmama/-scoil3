"""Print Spark-world camera positions for the training views of a DUSt3R/3DGS recon.

Applies the same normalisation as clean_splat.py (median centre + robust extent)
and the viewer's 180-degree X flip, so the numbers can be fed straight to the
frontend debug hook.

  python tools/splat_view_cameras.py --recon D:/AI/tmp/sv3d_576/recon \
      --ply D:/AI/tmp/sv3d_576/splat.ply --frame 0
"""
import argparse
import json

import numpy as np


def read_xyz(path):
    raw = open(path, "rb").read()
    end = raw.find(b"end_header\n") + len(b"end_header\n")
    header = raw[:end].decode("ascii")
    n = int(header.split("element vertex ")[1].split()[0])
    props = []
    for line in header.splitlines():
        if line.startswith("property "):
            props.append(line.split()[-1])
    stride = 4 * len(props)
    arr = np.frombuffer(raw[end:end + n * stride], dtype=np.uint8).reshape(n, stride)
    xyz = arr[:, :12].copy().view("<f4").reshape(n, 3).astype(np.float64)
    return xyz


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--recon", required=True)
    ap.add_argument("--ply", required=True)
    ap.add_argument("--frame", type=int, default=0)
    ap.add_argument("--extent", type=float, default=2.0)
    args = ap.parse_args()

    xyz = read_xyz(args.ply)
    centre = np.median(xyz, axis=0)
    extent = float(np.max(np.percentile(xyz, 98, axis=0) - np.percentile(xyz, 2, axis=0)))
    k = args.extent / max(extent, 1e-9)

    cams = np.load(f"{args.recon}/cameras.npz", allow_pickle=True)
    poses = cams["poses"]
    i = args.frame
    P = poses[i]
    eye = (P[:3, 3] - centre) * k
    fwd = P[:3, :3] @ np.array([0.0, 0.0, 1.0])
    up = P[:3, :3] @ np.array([0.0, -1.0, 0.0])

    def flip(v):
        return np.array([v[0], -v[1], -v[2]])

    eye_f = flip(eye)
    target_f = flip(eye + fwd * 0.5)
    up_f = flip(up)
    eye_f = eye_f.round(4).tolist()
    target_f = target_f.round(4).tolist()
    print(json.dumps({
        "frame": i,
        "centre": centre.round(4).tolist(),
        "scaleFactor": round(k, 4),
        "eye": eye_f,
        "target": target_f,
        "up": up_f.round(4).tolist(),
    }))
    print("CAM_DONE")


if __name__ == "__main__":
    main()
