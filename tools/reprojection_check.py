"""Reprojection consistency check: the gate that actually reacts to drift.

Given per-view colour images, per-view depth maps and per-view camera poses,
warp every view into its neighbour using the depth and score the two against
each other on the same pixel grid:

    reprojection_ncc  correlation of the warped view and the real neighbour
    reprojection_mae  mean absolute grey error inside the observed region

Both are computed only where the warp observed a pixel, so holes do not count
as disagreement.

Why this and not pairwise feature matching: in tools/synthetic_gate_experiment.py
a 1 m displacement of a 1.2 m wide building between two views left the ORB
inlier ratio unchanged, dropped pairwise NCC only from 0.99 to 0.81, and
dropped this metric from 0.99 to 0.07.

Input layout
  <views>/<name>.png        colour view
  <views>/<name>.npy        float32 depth in metres, same HxW as the colour
  <views>/poses.json        {"fx","fy","cx","cy",
                             "views":[{"name":..., "R":[[...]], "t":[...]}]}
  R,t map camera coordinates to world: X_world = R @ X_cam + t

Usage
  python tools/reprojection_check.py --views <dir> [--stride 1] [--out report.json]
                                     [--ncc-min 0.90] [--warn-min 0.85]

Exit code 0 = pass, 2 = fail, 1 = error.
"""
import argparse
import json
import sys
from pathlib import Path

import numpy as np
from PIL import Image

sys.path.insert(0, str(Path(__file__).resolve().parent))
from consistency_gate import ncc_arrays  # noqa: E402
from depth_warp_views import warp_view  # noqa: E402

NCC_MIN = 0.90    # provisional, from the synthetic drift sweep
WARN_MIN = 0.85   # provisional


def grey(rgb):
    return (0.299 * rgb[:, :, 0] + 0.587 * rgb[:, :, 1] + 0.114 * rgb[:, :, 2]).astype(np.float32)


def relative(R_a, t_a, R_b, t_b):
    """Camera a -> camera b transform as (R, t) with X_b = R @ X_a + t.

    R_a,t_a and R_b,t_b are camera-to-world (X_world = R @ X_cam + t).
    """
    return R_b.T @ R_a, R_b.T @ (t_a - t_b)


def score_pair(view_a, view_b, K, min_obs=0.05):
    img_a, depth_a, R_a, t_a = view_a
    img_b, depth_b, R_b, t_b = view_b
    R, t = relative(R_a, t_a, R_b, t_b)
    warped, mask = warp_view(img_a, depth_a, K, R, t)
    coverage = float(mask.mean())
    if coverage < min_obs:
        return {"coverage": round(coverage, 4), "ncc": None, "mae": None,
                "note": "too little of view A lands in view B"}
    wa = grey(warped)[mask]
    gb = grey(img_b)[mask]
    ncc = ncc_arrays(wa, gb)[0] if wa.std() > 1e-6 and gb.std() > 1e-6 else 0.0
    mae = float(np.abs(wa - gb).mean() / 255.0)
    return {"coverage": round(coverage, 4), "ncc": round(ncc, 4), "mae": round(mae, 4)}


def load_view(folder, spec, K):
    name = spec["name"]
    img_path = next(p for p in (folder / f"{name}.png", folder / f"{name}.jpg")
                    if p.exists())
    depth_path = folder / f"{name}.npy"
    img = np.asarray(Image.open(img_path).convert("RGB"))
    depth = np.load(depth_path).astype(np.float32)
    if depth.shape != img.shape[:2]:
        raise SystemExit(f"{name}: depth {depth.shape} != image {img.shape[:2]}")
    return (img, depth, np.asarray(spec["R"], dtype=np.float64),
            np.asarray(spec["t"], dtype=np.float64))


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--views", required=True)
    ap.add_argument("--stride", type=int, default=1)
    ap.add_argument("--ncc-min", type=float, default=NCC_MIN)
    ap.add_argument("--warn-min", type=float, default=WARN_MIN)
    ap.add_argument("--out", default=None)
    args = ap.parse_args()

    folder = Path(args.views)
    spec = json.loads((folder / "poses.json").read_text(encoding="utf-8"))
    K = (float(spec["fx"]), float(spec["fy"]), float(spec["cx"]), float(spec["cy"]))
    views = [load_view(folder, v, K) for v in spec["views"]]
    names = [v["name"] for v in spec["views"]]
    if len(views) < 2:
        print("need at least 2 views", file=sys.stderr)
        sys.exit(1)

    pairs = []
    for i in range(0, len(views) - args.stride):
        j = i + args.stride
        fwd = score_pair(views[i], views[j], K)
        bwd = score_pair(views[j], views[i], K)
        vals = [v["ncc"] for v in (fwd, bwd) if v["ncc"] is not None]
        ncc = round(float(np.mean(vals)), 4) if vals else None
        ok = ncc is not None and ncc >= args.ncc_min
        warn = ncc is not None and args.warn_min <= ncc < args.ncc_min
        pairs.append({"a": names[i], "b": names[j], "ncc": ncc,
                      "forward": fwd, "backward": bwd,
                      "verdict": "pass" if ok else ("warn" if warn else "fail")})
        shown = "n/a" if ncc is None else f"{ncc:.3f}"
        print(f"{names[i]} <-> {names[j]}  ncc={shown}  "
              f"fwd cov={fwd['coverage']:.2f}  {pairs[-1]['verdict']}", flush=True)

    good = [p["ncc"] for p in pairs if p["ncc"] is not None]
    median = round(float(np.median(good)), 4) if good else 0.0
    counts = {"pass": sum(p["verdict"] == "pass" for p in pairs),
              "warn": sum(p["verdict"] == "warn" for p in pairs),
              "fail": sum(p["verdict"] == "fail" for p in pairs)}
    # Drift in a single transition is enough to break registration, so the
    # aggregate is "all pairs pass", not a median.
    if counts["fail"]:
        verdict = "fail"
    elif counts["warn"]:
        verdict = "warn"
    else:
        verdict = "pass"
    report = {"verdict": verdict, "median_ncc": median, "pair_counts": counts,
              "views": len(views), "stride": args.stride,
              "thresholds": {"ncc_min": args.ncc_min, "warn_min": args.warn_min,
                             "basis": "synthetic drift sweep, tools/synthetic_gate_experiment.py",
                             "calibrated_on_generated_data": False},
              "pairs": pairs}
    if args.out:
        Path(args.out).write_text(json.dumps(report, indent=2), encoding="utf-8")
    print("VERDICT", verdict, "median_ncc", median, "pairs", counts)
    sys.exit(0 if verdict == "pass" else 2)


if __name__ == "__main__":
    main()
