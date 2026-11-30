"""Coarse pre-check for a set of multi-view images.

Measures how well neighbouring views agree, using two independent signals:
  1. Normalised cross-correlation (NCC) of a centre crop, after resizing every
     view to the same working resolution.
  2. Feature-match inlier ratio between neighbours (ORB + RANSAC fundamental
     matrix or homography, whichever fits better).  Needs OpenCV (cv2).

Both signals are viewpoint-dependent and neither certifies geometric
consistency.  A controlled experiment (tools/synthetic_gate_experiment.py)
showed that displacing a 1.2 m wide building by 1 m between two views leaves
the inlier ratio unchanged (~0.94 -> 0.96) and only drops NCC from 0.99 to
0.81, while a depth reprojection check of the same pair drops from 0.99 to
0.07.  Treat this script as a coarse "is this even the same scene" filter;
use tools/reprojection_check.py for the decision.

Views are downscaled to WORK_PX on the long side before both checks, so the
numbers mean the same thing for 576 px renders and 21 MP photographs.

The thresholds below are DEFAULTS, not calibrated values.  Use --calibrate on a
known-good capture to get the percentile table, then set --ncc-min /
--inlier-min from it.  The defaults must not be presented as a validated
production gate until that is done.

Usage
  python tools/consistency_gate.py --views <dir> [--order sorted|rings.json]
         [--stride N] [--calibrate] [--ncc-min X] [--inlier-min Y]
         [--ignore-black] [--out report.json]

Exit code 0 = pass, 2 = fail, 1 = error.
"""
import argparse
import json
import sys
from pathlib import Path

import numpy as np
from PIL import Image

NCC_MIN = 0.25        # DEFAULT, uncalibrated
INLIER_MIN = 0.25     # DEFAULT, uncalibrated
MIN_PAIR_PASS = 0.8   # fraction of adjacent pairs that must pass both checks
WORK_PX = 512         # long side used for both checks
CROP_PX = 384         # centre crop used for NCC


def load_gray(path, work_px=WORK_PX, crop_px=CROP_PX):
    """Grayscale float array: square-resized to work_px, then centre-cropped.

    A square resize throws away aspect ratio, but it is applied identically to
    every view, so the correlation stays comparable across mixed-size inputs.
    """
    img = Image.open(path).convert("L").resize((work_px, work_px), Image.LANCZOS)
    cw = min(crop_px, work_px)
    left = (work_px - cw) // 2
    return np.asarray(img.crop((left, left, left + cw, left + cw)), dtype=np.float32)


def ncc_arrays(a, b, ignore_black=False):
    """NCC of two same-shaped grayscale float arrays."""
    if a.shape != b.shape:
        raise SystemExit(f"shape mismatch {a.shape} vs {b.shape}")
    if ignore_black:
        # Warped views carry holes; comparing them against a black hole would
        # punish coverage, not consistency.
        keep = (a > 8) & (b > 8)
        if keep.mean() < 0.05:
            return 0.0, float(keep.mean())
    else:
        keep = np.ones(a.shape, dtype=bool)
    a = a[keep]
    b = b[keep]
    a = (a - a.mean()) / (a.std() + 1e-6)
    b = (b - b.mean()) / (b.std() + 1e-6)
    return float((a * b).mean()), float(keep.mean())


def centre_ncc(a_path, b_path, ignore_black=False):
    return ncc_arrays(load_gray(a_path), load_gray(b_path), ignore_black)


def inliers_gray(a, b):
    """ORB match + RANSAC (F or H, whichever fits better) on two uint8 arrays."""
    import cv2
    orb = cv2.ORB_create(4000)
    ka, da = orb.detectAndCompute(a, None)
    kb, db = orb.detectAndCompute(b, None)
    if da is None or db is None or len(ka) < 16 or len(kb) < 16:
        return 0.0, 0, "none"
    matcher = cv2.BFMatcher(cv2.NORM_HAMMING, crossCheck=True)
    matches = matcher.match(da, db)
    if len(matches) < 16:
        return 0.0, len(matches), "none"
    pa = np.float32([ka[m.queryIdx].pt for m in matches])
    pb = np.float32([kb[m.trainIdx].pt for m in matches])
    # A pure-rotation capture makes the fundamental matrix degenerate, so F
    # alone under-reports agreement on panorama-style paths.  Test both models
    # and keep the better fit.
    best_ratio, best_inl, best_model = 0.0, 0, "none"
    F, mask = cv2.findFundamentalMat(pa, pb, cv2.FM_RANSAC, 3.0, 0.99)
    if mask is not None and mask.size:
        inl = int(mask.sum())
        ratio = inl / max(len(matches), 1)
        best_ratio, best_inl, best_model = ratio, inl, "F"
    if len(matches) >= 8:
        H, hmask = cv2.findHomography(pa, pb, cv2.RANSAC, 4.0)
        if hmask is not None and hmask.size:
            inl = int(hmask.sum())
            ratio = inl / max(len(matches), 1)
            if ratio > best_ratio:
                best_ratio, best_inl, best_model = ratio, inl, "H"
    return best_ratio, best_inl, best_model


def feature_inliers(a_path, b_path, work_px=WORK_PX):
    try:
        import cv2
    except ImportError:
        raise SystemExit("opencv (cv2) is required for the inlier check: pip install opencv-python-headless")
    a = cv2.imread(str(a_path), cv2.IMREAD_GRAYSCALE)
    b = cv2.imread(str(b_path), cv2.IMREAD_GRAYSCALE)
    if a is None or b is None:
        return 0.0, 0, "none"
    a = cv2.resize(a, (work_px, work_px), interpolation=cv2.INTER_AREA)
    b = cv2.resize(b, (work_px, work_px), interpolation=cv2.INTER_AREA)
    return inliers_gray(a, b)


def ordered_views(view_dir, order, pattern=None):
    d = Path(view_dir)
    if order == "rings.json":
        spec = json.loads((d / "rings.json").read_text(encoding="utf-8"))
        files = []
        for ring in spec["rings"]:
            files.extend(d / f for f in ring["files"])
        return files
    if pattern:
        return sorted(p for p in d.glob(pattern) if p.is_file())
    for pat in ("*.png", "*.jpg", "*.JPG"):
        files = sorted(p for p in d.glob(pat))
        if files:
            return files
    return []


def percentiles(values):
    v = np.asarray(values, dtype=np.float64)
    return {f"p{int(q * 100):02d}": round(float(np.percentile(v, q * 100)), 4)
            for q in (0.0, 0.05, 0.25, 0.5, 0.75, 1.0)}


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--views", required=True)
    ap.add_argument("--order", default="sorted", choices=["sorted", "rings.json"])
    ap.add_argument("--stride", type=int, default=1,
                    help="compare view i with view i+stride (1 = neighbours)")
    ap.add_argument("--limit", type=int, default=0, help="use only the first N views")
    ap.add_argument("--glob", default=None, help="glob for view files, e.g. 'view_*.png'")
    ap.add_argument("--calibrate", action="store_true",
                    help="print percentile table instead of a verdict")
    ap.add_argument("--ignore-black", action="store_true",
                    help="drop pixels that are black in either view (warp holes)")
    ap.add_argument("--ncc-min", type=float, default=NCC_MIN)
    ap.add_argument("--inlier-min", type=float, default=INLIER_MIN)
    ap.add_argument("--out", default=None)
    args = ap.parse_args()

    files = ordered_views(args.views, args.order, args.glob)
    if args.limit:
        files = files[:args.limit]
    if len(files) < 3:
        print("need at least 3 views", file=sys.stderr)
        sys.exit(1)

    pairs = []
    for i in range(len(files)):
        j = i + args.stride
        if j >= len(files):
            continue
        a, b = files[i], files[j]
        ncc, kept = centre_ncc(a, b, args.ignore_black)
        inl, n, model = feature_inliers(a, b)
        ok = ncc >= args.ncc_min and inl >= args.inlier_min
        pairs.append({"a": a.name, "b": b.name, "ncc": round(ncc, 4),
                      "kept_pixels": round(kept, 4),
                      "inlier_ratio": round(inl, 4), "matches_inliers": n,
                      "model": model, "pass": ok})
        print(f"{a.name} -> {b.name}  ncc={ncc:.3f}  inlier={inl:.3f} ({model})  "
              f"{'PASS' if ok else 'FAIL'}", flush=True)

    nccs = [p["ncc"] for p in pairs]
    inls = [p["inlier_ratio"] for p in pairs]
    frac = sum(p["pass"] for p in pairs) / len(pairs)
    verdict = "calibrated" if args.calibrate else ("pass" if frac >= MIN_PAIR_PASS else "fail")
    report = {"verdict": verdict, "pass_fraction": round(frac, 4),
              "views": len(files), "stride": args.stride, "pairs": len(pairs),
              "work_px": WORK_PX, "crop_px": CROP_PX,
              "stats": {"ncc": percentiles(nccs), "inlier_ratio": percentiles(inls)},
              "thresholds": {"ncc_min": args.ncc_min, "inlier_min": args.inlier_min,
                             "pair_pass_min": MIN_PAIR_PASS, "calibrated": False},
              "pairs_detail": pairs}
    print("STATS ncc", report["stats"]["ncc"])
    print("STATS inlier", report["stats"]["inlier_ratio"])
    if args.out:
        Path(args.out).write_text(json.dumps(report, indent=2), encoding="utf-8")
    if not args.calibrate:
        print("VERDICT", verdict, "pass_fraction", round(frac, 3))
        sys.exit(0 if verdict == "pass" else 2)
    print("CALIBRATE_DONE")


if __name__ == "__main__":
    main()
