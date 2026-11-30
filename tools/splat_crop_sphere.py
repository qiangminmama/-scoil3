"""Keep only splats within a sphere around the cloud centre (remove backdrop shells).

  python tools/splat_crop_sphere.py --inp splat.ply --out splat.crop.ply --radius 0.75
"""
import argparse
from pathlib import Path

import numpy as np

TYPES = {"float": "<f4", "float32": "<f4", "double": "<f8", "uchar": "u1", "uint8": "u1"}


def read_ply(path):
    raw = Path(path).read_bytes()
    end = raw.find(b"end_header\n") + len(b"end_header\n")
    header = raw[:end].decode("ascii")
    count = int(header.split("element vertex ")[1].split()[0])
    props = []
    for line in header.splitlines():
        if line.startswith("property "):
            p = line.split()
            props.append((p[-1], TYPES.get(p[1], "<f4")))
    data = np.frombuffer(raw[end:end + count * np.dtype(props).itemsize], dtype=np.dtype(props)).copy()
    return header, data


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--inp", required=True)
    ap.add_argument("--out", required=True)
    ap.add_argument("--radius", type=float, required=True)
    ap.add_argument("--centre", default="", help="x,y,z (defaults to the median position)")
    args = ap.parse_args()

    header, d = read_ply(args.inp)
    xyz = np.stack([d["x"], d["y"], d["z"]], 1).astype(np.float64)
    centre = (np.array([float(v) for v in args.centre.split(",")], dtype=np.float64)
              if args.centre else np.median(xyz, axis=0))
    dist = np.linalg.norm(xyz - centre, axis=1)
    keep = d[dist <= args.radius]

    lines = []
    for line in header.splitlines():
        if line.startswith("element vertex "):
            lines.append(f"element vertex {len(keep)}")
        else:
            lines.append(line)
    head = ("\n".join(lines) + "\n").encode("ascii")
    Path(args.out).write_bytes(head + keep.tobytes())
    print({"in": len(d), "out": len(keep), "radius": args.radius,
           "centre": centre.round(4).tolist(), "bytes": Path(args.out).stat().st_size})
    print("CROP_DONE")


if __name__ == "__main__":
    main()
