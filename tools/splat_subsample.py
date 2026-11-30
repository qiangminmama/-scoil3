"""Subsample a 3DGS PLY (keep every Nth splat) for viewer-compatibility tests.

  python tools/splat_subsample.py --inp splat.ply --out splat.small.ply --keep 300000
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
    ap.add_argument("--keep", type=int, default=300000)
    args = ap.parse_args()

    header, data = read_ply(args.inp)
    n = len(data)
    if args.keep >= n:
        keep = data
    else:
        idx = np.linspace(0, n - 1, args.keep).astype(np.int64)
        keep = data[idx]

    lines = header.splitlines()
    out_header = []
    for line in lines:
        if line.startswith("element vertex "):
            out_header.append(f"element vertex {len(keep)}")
        else:
            out_header.append(line)
    head = ("\n".join(out_header) + "\n").encode("ascii")
    Path(args.out).write_bytes(head + keep.tobytes())
    print({"in": n, "out": len(keep), "bytes": Path(args.out).stat().st_size})
    print("SUBSAMPLE_DONE")


if __name__ == "__main__":
    main()
