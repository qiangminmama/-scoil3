"""Convert a COLMAP sparse model into the cameras.npz / points.npz that
tools/train_splat.py expects, and optionally a train/holdout split.

  python tools/colmap_to_cameras.py --model sparse/0 --out DIR [--holdout 0,8,16,24]

COLMAP stores world->camera (quaternion + translation); the trainer needs
camera->world, so the transform is inverted here (not in the trainer).
"""
import argparse
import json
from pathlib import Path

import numpy as np


def qvec2rotmat(q):
    w, x, y, z = q
    return np.array([
        [1 - 2 * y * y - 2 * z * z, 2 * x * y - 2 * z * w, 2 * x * z + 2 * y * w],
        [2 * x * y + 2 * z * w, 1 - 2 * x * x - 2 * z * z, 2 * y * z - 2 * x * w],
        [2 * x * z - 2 * y * w, 2 * y * z + 2 * x * w, 1 - 2 * x * x - 2 * y * y],
    ])


def read_cameras(path):
    cams = {}
    for line in Path(path).read_text(encoding="utf-8").splitlines():
        if not line.strip() or line.startswith("#"):
            continue
        parts = line.split()
        cam_id = int(parts[0])
        model = parts[1]
        width, height = int(parts[2]), int(parts[3])
        params = [float(x) for x in parts[4:]]
        cams[cam_id] = {"model": model, "w": width, "h": height, "params": params}
    return cams


def read_images(path):
    images = []
    lines = iter(line for line in Path(path).read_text(encoding="utf-8").splitlines()
                 if not line.lstrip().startswith("#"))
    for line in lines:
        if not line.strip():
            continue
        parts = line.split(maxsplit=9)
        next(lines, None)  # This image's observations can be empty.
        img_id = int(parts[0])
        q = [float(x) for x in parts[1:5]]
        t = np.array([float(x) for x in parts[5:8]])
        cam_id = int(parts[8])
        name = parts[9]
        images.append({"id": img_id, "q": q, "t": t, "cam": cam_id, "name": name})
    return images


def read_points(path):
    pts, cols = [], []
    for line in Path(path).read_text(encoding="utf-8").splitlines():
        if not line.strip() or line.startswith("#"):
            continue
        parts = line.split()
        pts.append([float(parts[1]), float(parts[2]), float(parts[3])])
        cols.append([int(parts[4]), int(parts[5]), int(parts[6])])
    return np.asarray(pts, np.float32), np.asarray(cols, np.uint8)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--model", required=True, help="COLMAP sparse model directory (text format)")
    ap.add_argument("--out", required=True)
    ap.add_argument("--holdout", default="", help="comma separated indices (sorted image order)")
    args = ap.parse_args()

    model = Path(args.model)
    cams = read_cameras(model / "cameras.txt")
    images = read_images(model / "images.txt")
    pts, cols = read_points(model / "points3D.txt")
    images.sort(key=lambda x: x["name"])

    poses, focals, focal_y, pps, sizes, names = [], [], [], [], [], []
    for im in images:
        R = qvec2rotmat(im["q"])
        t = im["t"]
        w2c = np.eye(4)
        w2c[:3, :3] = R
        w2c[:3, 3] = t
        c2w = np.linalg.inv(w2c)
        cam = cams[im["cam"]]
        p = cam["params"]
        if cam["model"] == "PINHOLE":
            fx, fy, cx, cy = p
        elif cam["model"] == "SIMPLE_PINHOLE":
            fx, cx, cy = p
            fy = fx
        else:
            raise ValueError(f"Undistort {cam['model']} cameras before exporting training data")
        poses.append(c2w)
        focals.append(fx)
        focal_y.append(fy)
        pps.append([cx, cy])
        sizes.append([cam["h"], cam["w"]])
        names.append(im["name"])

    poses = np.stack(poses).astype(np.float32)
    focals = np.asarray(focals, np.float32)
    focal_y = np.asarray(focal_y, np.float32)
    pps = np.asarray(pps, np.float32)
    sizes = np.asarray(sizes, np.int32)
    print(f"{len(images)} images registered, {len(pts)} sparse points")
    print(f"focal median {np.median(focals):.1f}, size {sizes[0].tolist()}")

    out = Path(args.out)
    out.mkdir(parents=True, exist_ok=True)
    hold = sorted({int(x) for x in args.holdout.split(",") if x != ""})
    keep = [i for i in range(len(names)) if i not in set(hold)]

    def dump(directory, idx):
        directory.mkdir(parents=True, exist_ok=True)
        np.savez(directory / "cameras.npz", poses=poses[idx], focals=focals[idx],
                 focal_y=focal_y[idx], pps=pps[idx], sizes=sizes[idx], names=np.array([names[i] for i in idx]))
        if idx == keep:
            np.savez(directory / "points.npz", pts=pts, cols=cols)

    dump(out / "train", keep)
    if hold:
        dump(out / "holdout", hold)

    meta = {"images": len(images), "points": int(len(pts)), "holdout": hold,
            "trainViews": len(keep), "source": str(model)}
    (out / "split.json").write_text(json.dumps(meta, indent=2), encoding="utf-8")
    print(json.dumps(meta))
    print("COLMAP_CONVERT_DONE")


if __name__ == "__main__":
    main()
