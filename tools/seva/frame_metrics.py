"""Cheap, GPU-free quality metrics for a SEVA 24-frame run.

Usage: python tools/seva/frame_metrics.py <run_dir> [--json out.json]

Metrics (all on a 256px-short-side grayscale copy, so runs are comparable):
- anchor_similarity: per-frame normalized correlation to anchor.png (1.0 = identical).
  Drops sharply on frames that have drifted away from the input photo.
- seam_jump: mean abs difference between consecutive frames (including the
  wrap-around pair last->first). Large spikes = visible popping in the orbit.
- sharpness: variance of the Laplacian; low values = blur/mush.

These are proxies. They do NOT measure back-side correctness; that needs
held-out real photos. Use them to catch regressions, not to certify quality.
"""
from __future__ import annotations

import argparse
import json
from pathlib import Path

import numpy as np
from PIL import Image

SIZE = 256


def load_gray(path: Path) -> np.ndarray:
    image = Image.open(path).convert("L")
    width, height = image.size
    scale = SIZE / min(width, height)
    image = image.resize((round(width * scale), round(height * scale)), Image.BILINEAR)
    return np.asarray(image, dtype=np.float32) / 255.0


def normalized_correlation(a: np.ndarray, b: np.ndarray) -> float:
    if a.shape != b.shape:
        raise ValueError(f"shape mismatch after normalization: {a.shape} vs {b.shape}")
    a = a - a.mean()
    b = b - b.mean()
    denom = float(np.sqrt((a * a).sum() * (b * b).sum())) or 1.0
    return float((a * b).sum() / denom)


def laplacian_variance(gray: np.ndarray) -> float:
    lap = (
        -4 * gray[1:-1, 1:-1]
        + gray[:-2, 1:-1] + gray[2:, 1:-1]
        + gray[1:-1, :-2] + gray[1:-1, 2:]
    )
    return float(lap.var())


def measure(run_dir: Path) -> dict:
    frames = sorted(run_dir.glob("frame-*.png"))
    if not frames:
        raise SystemExit(f"no frame-*.png in {run_dir}")
    grays = [load_gray(path) for path in frames]
    anchor = load_gray(run_dir / "anchor.png")
    anchor_sim = [normalized_correlation(anchor, g) for g in grays]
    jumps = [float(np.abs(grays[i] - grays[(i + 1) % len(grays)]).mean()) for i in range(len(grays))]
    sharp = [laplacian_variance(g) for g in grays]
    return {
        "frames": len(frames),
        "anchor_similarity": {
            "min": round(min(anchor_sim), 4),
            "mean": round(float(np.mean(anchor_sim)), 4),
            "last": round(anchor_sim[-1], 4),
        },
        "seam_jump": {
            "mean": round(float(np.mean(jumps)), 5),
            "max": round(max(jumps), 5),
            "max_at": int(np.argmax(jumps)),
        },
        "sharpness": {"min": round(min(sharp), 6), "mean": round(float(np.mean(sharp)), 6)},
        "per_frame": {
            "anchor_similarity": [round(v, 4) for v in anchor_sim],
            "seam_jump": [round(v, 5) for v in jumps],
            "sharpness": [round(v, 6) for v in sharp],
        },
    }


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("run_dir", type=Path)
    parser.add_argument("--json", type=Path)
    args = parser.parse_args()
    report = measure(args.run_dir)
    text = json.dumps(report, indent=2)
    if args.json:
        args.json.write_text(text, encoding="utf-8")
    summary = {k: v for k, v in report.items() if k != "per_frame"}
    print(json.dumps(summary, indent=2))


if __name__ == "__main__":
    main()
