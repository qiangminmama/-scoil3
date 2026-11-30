"""Write a frame-filling default camera into a world.json.

Uses the cleaned splat PLY to measure the visible radius, and the first DUSt3R
pose to pick the viewing direction (same side as the input image).  Falls back
to +Z when the estimated camera sits inside the cloud.

  python tools/splat_frame_camera.py --world data/local-worlds/sv3d-bridge-object \
      --ply <world>/splat.ply --recon D:/AI/tmp/sv3d_obj/recon --fov 55
"""
import argparse
import json
import math
from pathlib import Path

import numpy as np


def read_xyz(path):
    raw = Path(path).read_bytes()
    end = raw.find(b"end_header\n") + len(b"end_header\n")
    header = raw[:end].decode("ascii")
    n = int(header.split("element vertex ")[1].split()[0])
    props = [line.split()[-1] for line in header.splitlines() if line.startswith("property ")]
    stride = 4 * len(props)
    xyz = np.frombuffer(raw[end:end + n * stride], dtype=np.uint8).reshape(n, stride)[:, :12]
    return xyz.copy().view("<f4").reshape(n, 3).astype(np.float64)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--world", required=True)
    ap.add_argument("--ply", required=True)
    ap.add_argument("--recon", default="")
    ap.add_argument("--fov", type=float, default=55.0)
    ap.add_argument("--margin", type=float, default=1.25)
    ap.add_argument("--flip", action="store_true", default=True)
    args = ap.parse_args()

    xyz = read_xyz(args.ply)
    centre = np.median(xyz, axis=0)
    rel = xyz - centre
    radius = float(np.percentile(np.abs(rel), 97, axis=0).max())
    if radius <= 0:
        raise SystemExit("empty cloud")

    direction = np.array([0.0, 0.15, 1.0])
    if args.recon:
        cams = np.load(f"{args.recon}/cameras.npz", allow_pickle=True)
        eye = cams["poses"][0][:3, 3].astype(np.float64) - centre
        dist_eye = float(np.linalg.norm(eye))
        if dist_eye > 0.6 * radius:
            direction = eye / dist_eye
            direction[1] = max(direction[1], -0.2)
            direction = direction / np.linalg.norm(direction)
    if args.flip:
        direction = np.array([direction[0], -direction[1], -direction[2]])

    dist = radius / math.tan(math.radians(args.fov) / 2) * args.margin
    eye = (direction * dist).round(3)
    patch = {"camera": eye.tolist(), "cameraTarget": [0.0, 0.0, 0.0], "sceneRadius": round(radius, 3)}

    world = Path(args.world)
    meta_path = world / "world.json"
    meta = json.loads(meta_path.read_text(encoding="utf-8"))
    meta.update(patch)
    meta_path.write_text(json.dumps(meta, ensure_ascii=False, indent=2), encoding="utf-8")
    print(json.dumps({**patch, "world": str(world), "fov": args.fov,
                      "distance": round(dist, 3), "direction": direction.round(3).tolist()}))
    print("FRAME_DONE")


if __name__ == "__main__":
    main()
