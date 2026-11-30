"""Strip the f_rest_* (higher-order SH) properties from a 3DGS PLY, keeping SH0.

Spark's in-browser PLY loader handles the 13-21 MB SH0 worlds used so far but hangs on
an 85 MB SH3 file, so this produces a viewer-friendly SH0 copy without touching the
trained SH3 PLY.

  python tools/splat_to_sh0.py --inp splat.clean.ply --out splat.sh0.ply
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
            parts = line.split()
            props.append((parts[-1], TYPES.get(parts[1], "<f4")))
    dtype = np.dtype(props)
    data = np.frombuffer(raw[end:end + count * dtype.itemsize], dtype=dtype).copy()
    return header, props, data


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--inp", required=True)
    ap.add_argument("--out", required=True)
    args = ap.parse_args()

    header, props, data = read_ply(args.inp)
    keep = [(name, t) for name, t in props if not name.startswith("f_rest_")]
    out = np.zeros(len(data), dtype=keep)
    for name, _ in keep:
        out[name] = data[name]

    lines = header.splitlines()
    new_header = []
    for line in lines:
        if line.startswith("property ") and line.split()[-1].startswith("f_rest_"):
            continue
        new_header.append(line)
    head = ("\n".join(new_header) + "\n").encode("ascii")

    Path(args.out).write_bytes(head + out.tobytes())
    removed = len(props) - len(keep)
    print({"in": len(data), "removedProps": removed,
           "bytes": Path(args.out).stat().st_size})
    print("SH0_DONE")


if __name__ == "__main__":
    main()
