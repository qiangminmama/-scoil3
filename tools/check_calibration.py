"""Reject a COLMAP model whose camera is not physically plausible.

A set of near-identical views (or a pure pan/crop of one image) has no depth
information.  COLMAP does not fail in that case: it returns a model with a very
long focal length and the scene placed far away, which MVS then turns into a
relief.  The tell is in cameras.txt:

  * fx and fy differ by more than ~10% (a real camera has square pixels)
  * the focal length is far outside [0.5, 3.0] x max(width, height)

Measured on the gpt-lantern job: PINHOLE 1672x941, fx=20149.3, fy=8534.5 —
2.36x mismatch and 12x the image width.  That job was published as a one-sided
relief.

  python tools/check_calibration.py --model <colmap txt model dir>
  exit 0 = plausible, 3 = degenerate, 1 = error
"""
import argparse
import json
import sys
from pathlib import Path

F_RATIO_MAX = 0.10       # |fx - fy| / max(fx, fy)
F_MIN_SCALE = 0.5        # f >= 0.5 * max(w, h)
F_MAX_SCALE = 3.0        # f <= 3.0 * max(w, h)


def parse_cameras(path):
    cams = []
    for line in Path(path).read_text(encoding="utf-8").splitlines():
        if not line.strip() or line.startswith("#"):
            continue
        f = line.split()
        cams.append({"id": int(f[0]), "model": f[1], "width": int(f[2]),
                     "height": int(f[3]), "params": [float(v) for v in f[4:]]})
    return cams


def check(camera):
    model, w, h, p = camera["model"], camera["width"], camera["height"], camera["params"]
    if model in ("PINHOLE", "OPENCV"):
        fx, fy = (p[0], p[1]) if model == "PINHOLE" else (p[0], p[1])
    elif model == "SIMPLE_PINHOLE":
        fx = fy = p[0]
    else:
        return {"model": model, "ok": None, "reason": "camera model not checked"}
    longest = max(w, h)
    ratio = abs(fx - fy) / max(fx, fy)
    fmin, fmax = F_MIN_SCALE * longest, F_MAX_SCALE * longest
    problems = []
    if ratio > F_RATIO_MAX:
        problems.append(f"fx/fy mismatch {ratio:.2f} > {F_RATIO_MAX}")
    if not (fmin <= fx <= fmax) or not (fmin <= fy <= fmax):
        problems.append(f"focal {fx:.0f}/{fy:.0f} outside [{fmin:.0f}, {fmax:.0f}]")
    return {"model": model, "width": w, "height": h, "fx": round(fx, 1), "fy": round(fy, 1),
            "focalRatio": round(ratio, 4),
            "focalOverLongestSide": round(fx / longest, 3),
            "ok": not problems, "problems": problems}


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--model", required=True, help="directory containing cameras.txt")
    ap.add_argument("--out", default=None)
    args = ap.parse_args()

    cameras = parse_cameras(Path(args.model) / "cameras.txt")
    if not cameras:
        print("no cameras in model", file=sys.stderr)
        sys.exit(1)
    results = [check(c) for c in cameras]
    bad = [r for r in results if r["ok"] is False]
    verdict = "degenerate_calibration" if bad else "plausible"
    report = {"verdict": verdict, "cameras": results}
    if args.out:
        Path(args.out).write_text(json.dumps(report, indent=2), encoding="utf-8")
    for r in results:
        print(json.dumps(r))
    print("VERDICT", verdict)
    sys.exit(3 if bad else 0)


if __name__ == "__main__":
    main()
