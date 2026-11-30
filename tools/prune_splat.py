"""Prune a trained splat: low alpha, over-large gaussians, and near-camera floaters.

Near-camera gaussians sit between the lens and the subject; they splat into the
big blurry blobs that dominate the error in outdoor captures.

  python tools/prune_splat.py --ply in.ply --cameras cameras.npz --out out.ply
"""
import argparse
from pathlib import Path

import numpy as np
import torch

import importlib.util

spec = importlib.util.spec_from_file_location("rt", "/root/render_turntable.py")
rt = importlib.util.module_from_spec(spec)
spec.loader.exec_module(rt)
spec2 = importlib.util.spec_from_file_location("ts", "/root/train_splat.py")
ts = importlib.util.module_from_spec(spec2)
spec2.loader.exec_module(ts)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--ply", required=True)
    ap.add_argument("--cameras", required=True)
    ap.add_argument("--out", required=True)
    ap.add_argument("--alpha-min", type=float, default=0.05)
    ap.add_argument("--scale-pct", type=float, default=99.0)
    ap.add_argument("--near", type=float, default=0.35, help="cull within this distance of a camera")
    ap.add_argument("--keep", type=int, default=0, help="cap gaussian count (0 = no cap)")
    args = ap.parse_args()

    means, quats, scales, opacity, sh = rt.load_splat_ply(args.ply)
    n0 = len(means)
    alpha = 1.0 / (1.0 + np.exp(-opacity.astype(np.float64)))
    size = np.exp(scales.astype(np.float64)).max(1)

    keep = alpha > args.alpha_min
    keep &= size <= np.percentile(size[keep], args.scale_pct)

    cams = np.load(args.cameras, allow_pickle=True)
    pos = cams["poses"][:, :3, 3].astype(np.float64)
    d = np.linalg.norm(means[:, None, :] - pos[None, :, :], axis=2).min(1)
    near = d < args.near
    keep &= ~near

    print(f"{n0} -> {int(keep.sum())}  (near-camera culled: {int(near.sum())})")
    means, quats, scales, opacity, sh = (a[keep] for a in (means, quats, scales, opacity, sh))
    if args.keep and len(means) > args.keep:
        order = np.argsort(-alpha[keep])[: args.keep]
        means, quats, scales, opacity, sh = (a[order] for a in (means, quats, scales, opacity, sh))

    ts.write_ply(args.out, means, quats, scales, opacity, sh)
    print(f"{len(means)} gaussians, {Path(args.out).stat().st_size/1e6:.1f} MB")
    print("PRUNE_DONE")


if __name__ == "__main__":
    main()
