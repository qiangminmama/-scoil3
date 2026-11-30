"""Merge a left and a right SEVA arc into one two-sided orbit frame set.

Both arcs start from the same reference photo: the right one leaves the camera
clockwise, the left one counter-clockwise. Each half therefore never gets far
from the photo, which is where a single-image view synthesis model keeps the
subject's identity. The halves are interleaved back into one path:

    far left ... near left | reference | near right ... far right

Both halves re-emit the reference as their frame 000, so one copy is dropped.
``13 + 12`` frames give exactly the 24 the web gallery expects.

Usage:
  python tools/seva/merge_orbit.py --right tune-right-17 --left tune-left-16 --name woman-two-sided
"""
from __future__ import annotations

import argparse
import json
import shutil
from pathlib import Path

import numpy as np
from PIL import Image

ROOT = Path(__file__).resolve().parents[2]
VIEWS = ROOT / "data" / "seva-views"


def load(run_id: str) -> list[Path]:
    frames = sorted((VIEWS / run_id).glob("frame-*.png"), key=lambda p: int(p.stem.split("-")[-1]))
    if len(frames) < 3:
        raise SystemExit(f"need at least 3 frames in {VIEWS / run_id}, found {len(frames)}")
    return frames


def grey(path: Path, size: int = 128) -> np.ndarray:
    with Image.open(path) as image:
        return np.asarray(image.convert("L").resize((size, size)), dtype=np.float32)


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--right", required=True, help="run that left the reference camera clockwise")
    ap.add_argument("--left", required=True, help="run that left it counter-clockwise")
    ap.add_argument("--name", required=True, help="output run id under data/seva-views")
    ap.add_argument("--max-ref-diff", type=float, default=1.0,
                    help="abort when the two frame 000 are not the same photo")
    args = ap.parse_args()

    right, left = load(args.right), load(args.left)
    diff = float(np.abs(grey(right[0]) - grey(left[0])).mean())
    if diff > args.max_ref_diff:
        raise SystemExit(f"frame 000 of {args.right} and {args.left} differ by {diff:.2f}; they are not the same reference")

    sequence = list(reversed(left[1:])) + right          # far left .. near left, reference, near right .. far right
    out = VIEWS / args.name
    out.mkdir(parents=True, exist_ok=True)
    for old in out.glob("frame-*.png"):
        old.unlink()
    for index, source in enumerate(sequence):
        shutil.copyfile(source, out / f"frame-{index:03d}.png")
    anchor = VIEWS / args.right / "anchor.png"
    if anchor.is_file():
        shutil.copyfile(anchor, out / "anchor.png")

    meta = {"merged": True, "layout": "left(far..near) + reference + right(near..far)", "sources": [args.left, args.right]}
    for run_id in (args.right, args.left):
        path = VIEWS / run_id / "run.json"
        if path.is_file():
            meta[run_id] = json.loads(path.read_text(encoding="utf-8"))
    meta["frameCount"] = len(sequence)
    meta["seconds"] = sum(float(meta[r].get("seconds") or 0) for r in (args.right, args.left))
    (out / "run.json").write_text(json.dumps(meta, indent=2), encoding="utf-8")
    print(json.dumps({"out": str(out), "frames": len(sequence), "left": len(left), "right": len(right),
                      "referenceDiff": round(diff, 3), "seconds": meta["seconds"]}, indent=2))


if __name__ == "__main__":
    main()
