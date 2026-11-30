"""Audit a finished SEVA run for likely scene/appearance drift before MVS.

Usage:
  python audit_run.py /opt/wm/seva/runs/<name>
  python audit_run.py data/seva-views/<name>

Reports exact PNG/frame count, sizes, colour shifts, and adjacent-view changes.
It deliberately does not claim geometric consistency from pixel similarity alone.
"""
from __future__ import annotations

import argparse
import json
from pathlib import Path

import numpy as np
from PIL import Image


def frames_in(root: Path) -> list[Path]:
    candidates = [
        root / "out/img2trajvid_s-prob/scene/samples-rgb",
        root / "samples-rgb",
        root,
    ]
    for folder in candidates:
        files = sorted(folder.glob("frame-*.png"))
        if files:
            return files
        # The live remote directory uses 000.png..024.png; don't include
        # anchor/input PNGs from the parent run directory.
        files = sorted(
            path for path in folder.glob("*.png")
            if path.stem.isdigit()
        )
        if files:
            return files
    return []


def load_rgb(path: Path, size: int = 192) -> np.ndarray:
    with Image.open(path) as image:
        return np.asarray(image.convert("RGB").resize((size, size)), dtype=np.float32) / 255.0


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("run_dir", type=Path)
    parser.add_argument("--max-adjacent-rgb-diff", type=float, default=0.14)
    args = parser.parse_args()

    files = frames_in(args.run_dir)
    if len(files) < 3:
        raise SystemExit(f"FAIL: expected >=3 PNG frames, found {len(files)} under {args.run_dir}")

    images = [load_rgb(path) for path in files]
    adjacent = np.array([np.abs(b - a).mean() for a, b in zip(images, images[1:])])
    anchor_delta = np.array([np.abs(image - images[0]).mean() for image in images[1:]])
    means = np.array([image.mean(axis=(0, 1)) for image in images])
    channel_drift = np.abs(means - means[0]).mean(axis=1)
    sizes = []
    for path in files:
        with Image.open(path) as image:
            sizes.append(image.size)

    report = {
        "frames": len(files),
        "unique_sizes": sorted({f"{w}x{h}" for w, h in sizes}),
        "adjacent_rgb_diff_mean": float(adjacent.mean()),
        "adjacent_rgb_diff_p95": float(np.percentile(adjacent, 95)),
        "anchor_rgb_diff_p95": float(np.percentile(anchor_delta, 95)),
        "channel_mean_drift_p95": float(np.percentile(channel_drift, 95)),
        "worst_adjacent_pair": int(np.argmax(adjacent)),
        "max_adjacent_rgb_diff_threshold": args.max_adjacent_rgb_diff,
        "pixel_drift_warning": bool(np.percentile(adjacent, 95) > args.max_adjacent_rgb_diff),
        "note": "Pixel diff is a screening signal, not a geometry/SfM validation.",
    }
    print(json.dumps(report, indent=2))
    if report["pixel_drift_warning"]:
        raise SystemExit(2)


if __name__ == "__main__":
    main()
