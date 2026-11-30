"""Negative control: does a smooth warp of a real photo move the pair-gate score?

Takes a real photograph pair, deforms the second image with a smooth random
displacement field of increasing amplitude, and records the NCC and RANSAC
inlier ratio the gate reports.

Result (IMG_2331/IMG_2332 of the Gerrard Hall capture, 512 px): NCC goes
0.621 -> 0.642 while the field amplitude grows 0 -> 16 px, and the inlier ratio
stays inside a 0.22-0.28 noise band.  In other words, on real photographs the
pair gate measures coarse layout resemblance, not pixel alignment, so it cannot
certify consistency either.  Keep this script as evidence for that claim; the
positive result is in tools/synthetic_gate_experiment.py.

  python tools/gate_sensitivity.py --a <img> --b <img> [--out report.json]
"""
import argparse
import json
import sys
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parent))
from consistency_gate import (  # noqa: E402
    INLIER_MIN, NCC_MIN, WORK_PX, inliers_gray, ncc_arrays,
)

AMPLITUDES = [0.0, 0.5, 1.0, 2.0, 4.0, 8.0, 16.0]


def load(path, work_px=WORK_PX):
    import cv2
    img = cv2.imread(str(path), cv2.IMREAD_GRAYSCALE)
    if img is None:
        raise SystemExit(f"cannot read {path}")
    return cv2.resize(img, (work_px, work_px), interpolation=cv2.INTER_AREA)


def deformation(shape, amplitude, seed, sigma=48.0):
    """Smooth random displacement field with max magnitude ~= amplitude."""
    import cv2
    h, w = shape
    rng = np.random.default_rng(seed)
    dx = cv2.GaussianBlur(rng.normal(0, 1, (h, w)).astype(np.float32), (0, 0), sigma)
    dy = cv2.GaussianBlur(rng.normal(0, 1, (h, w)).astype(np.float32), (0, 0), sigma)
    peak = max(abs(dx).max(), abs(dy).max(), 1e-6)
    scale = amplitude / peak
    return dx * scale, dy * scale


def warp(img, dx, dy):
    import cv2
    h, w = img.shape
    xx, yy = np.meshgrid(np.arange(w, dtype=np.float32), np.arange(h, dtype=np.float32))
    return cv2.remap(img, xx + dx, yy + dy, cv2.INTER_CUBIC, borderMode=cv2.BORDER_REFLECT)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--a", required=True)
    ap.add_argument("--b", required=True)
    ap.add_argument("--seed", type=int, default=7)
    ap.add_argument("--out", default=None)
    args = ap.parse_args()

    a = load(args.a)
    b = load(args.b)
    rows = []
    for amp in AMPLITUDES:
        dx, dy = deformation(a.shape, amp, args.seed)
        warped = warp(b, dx, dy)
        ncc, _ = ncc_arrays(a.astype(np.float32), warped.astype(np.float32))
        inl, n, model = inliers_gray(a, warped)
        ok = ncc >= NCC_MIN and inl >= INLIER_MIN
        rows.append({"amplitude_px": amp, "ncc": round(ncc, 4),
                     "inlier_ratio": round(inl, 4), "matches": n, "model": model,
                     "pass": ok})
        print(f"amp={amp:5.1f}px  ncc={ncc:.3f}  inlier={inl:.3f} ({model})  "
              f"{'PASS' if ok else 'FAIL'}", flush=True)

    first_fail = next((r["amplitude_px"] for r in rows if not r["pass"]), None)
    report = {"pair": [Path(args.a).name, Path(args.b).name], "seed": args.seed,
              "work_px": WORK_PX,
              "thresholds": {"ncc_min": NCC_MIN, "inlier_min": INLIER_MIN},
              "first_failing_amplitude_px": first_fail, "rows": rows}
    if args.out:
        Path(args.out).write_text(json.dumps(report, indent=2), encoding="utf-8")
    print("SENSITIVITY_DONE first_failing_amplitude_px", first_fail)


if __name__ == "__main__":
    main()
