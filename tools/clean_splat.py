"""Post-process a 3DGS PLY for viewing: normalise scale and drop degenerate splats.

Steps (each reported in the output JSON):
  1. centre the scene on the median position and scale its robust extent to
     --extent metres (DUSt3R/COLMAP scale is arbitrary; viewers need metres)
  2. clamp the largest Gaussian axis to --max-axis (fraction of the extent)
  3. drop splats whose axis ratio exceeds --max-aspect (streak artifacts)
  4. drop nearly transparent splats (opacity < --min-opacity)

Works on INRIA binary PLY written by train_splat.py.
"""
import argparse
import json
import math

import numpy as np


def read_ply(path):
    raw = open(path, "rb").read()
    end = raw.find(b"end_header\n") + len(b"end_header\n")
    header = raw[:end].decode("ascii")
    n = int(header.split("element vertex ")[1].split()[0])
    props = [l.split()[-1] for l in header.splitlines() if l.startswith("property")]
    dtype = np.dtype([(p, "<f4") for p in props])
    data = np.frombuffer(raw[end:end + n * dtype.itemsize], dtype=dtype).copy()
    return header, data


def write_ply(path, header_template, data):
    n = len(data)
    lines = header_template.splitlines()
    lines = [("element vertex %d" % n) if l.startswith("element vertex") else l for l in lines]
    header = ("\n".join(lines) + "\n").encode("ascii")
    with open(path, "wb") as fh:
        fh.write(header)
        fh.write(data.tobytes())


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--inp", required=True)
    ap.add_argument("--out", required=True)
    ap.add_argument("--report", required=True)
    ap.add_argument("--extent", type=float, default=2.0)
    ap.add_argument("--max-axis", type=float, default=0.05)
    ap.add_argument("--max-aspect", type=float, default=15.0)
    ap.add_argument("--min-opacity", type=float, default=0.02)
    args = ap.parse_args()

    header, d = read_ply(args.inp)
    n0 = len(d)
    xyz = np.stack([d["x"], d["y"], d["z"]], 1).astype(np.float64)
    centre = np.median(xyz, axis=0)
    extent = float(np.max(np.percentile(xyz, 98, axis=0) - np.percentile(xyz, 2, axis=0)))
    k = args.extent / max(extent, 1e-9)

    d["x"], d["y"], d["z"] = (xyz - centre).T * k
    log_k = math.log(k)
    s_log = np.stack([d["scale_0"], d["scale_1"], d["scale_2"]], 1).astype(np.float64) + log_k
    max_log = math.log(args.max_axis * args.extent)
    s_log = np.minimum(s_log, max_log)
    d["scale_0"], d["scale_1"], d["scale_2"] = s_log.T

    s = np.exp(s_log)
    aspect = s.max(1) / np.maximum(s.min(1), 1e-12)
    opacity = 1.0 / (1.0 + np.exp(-d["opacity"].astype(np.float64)))
    keep = (aspect <= args.max_aspect) & (opacity >= args.min_opacity)
    d = d[keep]

    write_ply(args.out, header, d)
    report = {
        "in": n0,
        "out": int(len(d)),
        "removedAspect": int(np.sum(aspect > args.max_aspect)),
        "removedOpacity": int(np.sum(opacity < args.min_opacity)),
        "scaleFactor": round(k, 4),
        "extentAfter": args.extent,
        "maxAxisMetres": args.max_axis * args.extent,
    }
    with open(args.report, "w", encoding="utf-8") as fh:
        json.dump(report, fh, ensure_ascii=False, indent=2)
    print(json.dumps(report, ensure_ascii=False))


if __name__ == "__main__":
    main()
