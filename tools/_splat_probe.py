"""Probe a 3DGS PLY: radial density, colour, scale and opacity stats."""
import argparse
import struct
from pathlib import Path

import numpy as np

SH_C0 = 0.28209479177387814


def load_ply(path):
    raw = Path(path).read_bytes()
    end = raw.index(b"end_header\n") + len(b"end_header\n")
    header = raw[:end].decode("ascii", "replace")
    count = int([l for l in header.splitlines() if l.startswith("element vertex")][0].split()[-1])
    props = [l.split()[-1] for l in header.splitlines() if l.startswith("property float")]
    arr = np.frombuffer(raw[end:end + count * len(props) * 4], dtype="<f4").reshape(count, len(props))
    return header, props, arr


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("ply")
    args = ap.parse_args()
    header, props, a = load_ply(args.ply)
    idx = {p: i for i, p in enumerate(props)}
    xyz = a[:, [idx["x"], idx["y"], idx["z"]]].astype(np.float64)
    rgb = np.clip(a[:, [idx["f_dc_0"], idx["f_dc_1"], idx["f_dc_2"]]] * SH_C0 + 0.5, 0, 1)
    op = 1.0 / (1.0 + np.exp(-a[:, idx["opacity"]].astype(np.float64)))
    sc = np.exp(a[:, [idx["scale_0"], idx["scale_1"], idx["scale_2"]]].astype(np.float64))
    print("props", len(props), "n", len(a))
    lo, hi = xyz.min(0), xyz.max(0)
    print("bbox lo", np.round(lo, 4), "hi", np.round(hi, 4), "size", np.round(hi - lo, 4))
    print("center", np.round((lo + hi) / 2, 4))
    r = np.linalg.norm(xyz - (lo + hi) / 2, axis=1)
    print("radius p50/p90/p99/max", np.round(np.percentile(r, [50, 90, 99, 100]), 4))
    print("scale max-axis p50/p90/p99", np.round(np.percentile(sc.max(1), [50, 90, 99]), 4))
    print("opacity p05/p50/p95", np.round(np.percentile(op, [5, 50, 95]), 3))
    val = rgb.max(1)
    sat = np.where(val > 1e-6, (val - rgb.min(1)) / np.maximum(val, 1e-6), 0)
    print("white-ish frac (val>0.75,sat<0.12)", round(float(((val > 0.75) & (sat < 0.12)).mean()), 3))
    print(" mean rgb", np.round(rgb.mean(0), 3))

    bins = np.linspace(0, np.percentile(r, 99.5), 13)
    print(f"{'r_lo':>6} {'r_hi':>6} {'n':>7} {'val':>5} {'sat':>5} {'op':>5} {'smax':>7}")
    for i in range(len(bins) - 1):
        m = (r >= bins[i]) & (r < bins[i + 1])
        if m.sum() == 0:
            continue
        print(f"{bins[i]:6.3f} {bins[i+1]:6.3f} {int(m.sum()):7d} "
              f"{val[m].mean():5.3f} {sat[m].mean():5.3f} {op[m].mean():5.3f} "
              f"{sc[m].max(1).mean():7.4f}")


if __name__ == "__main__":
    main()
