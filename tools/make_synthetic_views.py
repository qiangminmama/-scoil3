"""Write a synthetic multi-view fixture (colour + depth + poses) for the gates.

Uses the rasteriser in tools/synthetic_gate_experiment.py, so the ground truth
is exact: one box is optionally displaced by --drift-m to emulate the kind of
cross-view drift a generator produces.

  python tools/make_synthetic_views.py --out <dir> [--views 6] [--drift-m 0.4]
"""
import argparse
import json
import sys
from pathlib import Path

import numpy as np
from PIL import Image

sys.path.insert(0, str(Path(__file__).resolve().parent))
from synthetic_gate_experiment import camera, intrinsics, render, scene  # noqa: E402


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--out", required=True)
    ap.add_argument("--views", type=int, default=6)
    ap.add_argument("--step-deg", type=float, default=4.0)
    ap.add_argument("--drift-m", type=float, default=0.0,
                    help="displace the third box by this many metres")
    ap.add_argument("--drift-view", type=int, default=3,
                    help="index of the first view that shows the displaced box")
    args = ap.parse_args()

    out = Path(args.out)
    out.mkdir(parents=True, exist_ok=True)
    K = intrinsics()
    fx, fy, cx, cy = K

    views = []
    for i in range(args.views):
        az = i * args.step_deg
        R_wc, t_wc = camera(az)
        shift = (args.drift_m, 0.0, 0.0) if i >= args.drift_view else (0.0, 0.0, 0.0)
        verts, faces, cols = scene(shift=shift)
        rgb, depth = render(verts, faces, cols, K, R_wc, t_wc)
        name = f"view_{i:02d}"
        Image.fromarray(rgb).save(out / f"{name}.png")
        np.save(out / f"{name}.npy", depth.astype(np.float32))
        # the renderer returns world->camera; poses.json wants camera->world
        R_cw = R_wc.T
        t_cw = -R_cw @ t_wc
        views.append({"name": name, "R": R_cw.tolist(), "t": t_cw.tolist()})

    spec = {"fx": fx, "fy": fy, "cx": cx, "cy": cy, "views": views}
    (out / "poses.json").write_text(json.dumps(spec, indent=2), encoding="utf-8")
    print("SYNTHETIC_VIEWS_DONE", out, "views", args.views, "drift_m", args.drift_m)


if __name__ == "__main__":
    main()
