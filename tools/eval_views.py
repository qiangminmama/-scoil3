"""Per-frame quality metrics for a SEVA turntable.

A clean white-background product shot has a stable ink footprint: the subject
rotates, but the amount of non-white pixel area barely changes. SEVA's failure
mode past ~40 degrees of yaw is to extrude a translucent dark "curtain" behind
the subject, which is a *low-contrast* defect: it stays under a hard "is it ink"
threshold, so a plain ink count does not see it.

Two metrics do see it:
  * ``mid``  - fraction of pixels in the 120..235 luminance band. A clean frame
    has mid-greys only on the subject's own edges; a ghost adds a large soft
    grey area.
  * ``diff`` - mean |frame - previous frame| in luminance. A turntable moves
    smoothly, so a jump in frame-to-frame change marks where the model stopped
    interpolating and started inventing.

Usage:
    python tools/eval_views.py <frame_dir> [--json out.json]
"""
from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

import numpy as np
from PIL import Image

WHITE_CUTOFF = 200  # a pixel is "ink" if any channel is darker than this
MID_LO, MID_HI = 120, 235


def lum(img: Image.Image) -> np.ndarray:
    return np.asarray(img.convert("L"), dtype=np.float32)


def metrics(path: Path, prev: np.ndarray | None) -> dict:
    with Image.open(path) as img:
        y = lum(img)
    rgb = np.asarray(Image.open(path).convert("RGB"), dtype=np.uint8)
    mask = rgb.min(axis=2) < WHITE_CUTOFF
    h, w = y.shape
    ink = int(mask.sum())
    mid = float(((y > MID_LO) & (y <= MID_HI)).mean())
    diff = float(np.abs(y - prev).mean()) if prev is not None else 0.0
    if not ink:
        return {"frame": path.name, "ink_ratio": 0.0, "bbox_w": 0, "bbox_h": 0,
                "spread": 0.0, "mid": round(mid, 4), "diff": round(diff, 4)}
    ys, xs = np.nonzero(mask)
    x0, x1 = int(xs.min()), int(xs.max())
    y0, y1 = int(ys.min()), int(ys.max())
    col_ink = mask.sum(axis=0).astype(np.float64)
    cx = float((col_ink * np.arange(w)).sum() / col_ink.sum())
    spread = float(np.sqrt(((np.arange(w) - cx) ** 2 * col_ink).sum() / col_ink.sum()) / w)
    return {
        "frame": path.name,
        "ink_ratio": round(ink / (h * w), 4),
        "bbox_w": x1 - x0 + 1,
        "bbox_h": y1 - y0 + 1,
        "spread": round(spread, 4),
        "mid": round(mid, 4),
        "diff": round(diff, 4),
    }


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("frame_dir", type=Path)
    ap.add_argument("--json", type=Path)
    args = ap.parse_args()

    frames = sorted(p for p in args.frame_dir.glob("*.png") if p.stem.isdigit())
    if not frames:
        print(f"no numbered frames in {args.frame_dir}", file=sys.stderr)
        return 2
    rows, prev = [], None
    for p in frames:
        rows.append(metrics(p, prev))
        prev = lum(Image.open(p))

    # A frame is suspicious when its soft-grey mass or its frame-to-frame jump
    # clearly exceeds the run's own early baseline (the first third of the arc,
    # which is inside the range the model can infer).
    n_base = max(3, len(rows) // 3)
    mid_base = float(np.median([r["mid"] for r in rows[:n_base]])) or 1e-6
    diff_base = float(np.median([r["diff"] for r in rows[1:n_base + 1]])) or 1e-6

    print(f"{'frame':>7} {'ink%':>7} {'mid%':>7} {'midx':>6} {'diff':>7} {'diffx':>6}")
    flagged = []
    for r in rows:
        mx = r["mid"] / mid_base
        dx = r["diff"] / diff_base
        flag = ""
        if mx > 1.6 or dx > 2.5:
            flag = " <-- ghost"
            flagged.append(r["frame"])
        print(f"{r['frame']:>7} {r['ink_ratio'] * 100:6.2f} {r['mid'] * 100:6.2f} "
              f"{mx:6.2f} {r['diff']:7.4f} {dx:6.2f}{flag}")
    if flagged:
        print(f"\nfirst flagged frame: {flagged[0]}  ({len(flagged)} of {len(rows)} flagged)")
    else:
        print("\nno frame looks like a ghost by mid-grey mass or frame-to-frame jump")
    if args.json:
        args.json.write_text(json.dumps(rows, indent=2), encoding="utf-8")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
