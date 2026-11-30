"""Merge chained SEVA hops into one evenly-spaced frame set for the web gallery.

Each hop re-anchors on the previous hop's last frame, so hop N's frame 000 is a
near-duplicate of hop N-1's final frame. This tool drops those duplicate joins,
then samples N frames evenly across the whole trajectory and writes them as
``frame-000.png .. frame-{N-1}.png`` next to the anchor and a provenance
``run.json``, which is the layout ``app/seva_views.py`` serves.

Usage:
  python tools/seva/merge_runs.py --name woman-orbit-80 \
      --runs prod-chain40-h1 prod-chain40-h2 --frames 24 \
      --anchor data/seva-views/anchor-woman.png
"""
from __future__ import annotations

import argparse
import json
import shutil
from pathlib import Path

import cv2
import numpy as np
from PIL import Image

ROOT = Path(__file__).resolve().parents[2]
VIEWS = ROOT / "data" / "seva-views"


def load_frames(directory: Path) -> list[Path]:
    numbered = sorted(
        (p for p in directory.glob("*.png") if p.stem.isdigit()), key=lambda p: int(p.stem)
    )
    if numbered:
        return numbered
    return sorted(directory.glob("frame-*.png"), key=lambda p: int(p.stem.split("-")[-1]))


def thumb(path: Path, size: int = 128) -> np.ndarray:
    with Image.open(path) as image:
        return np.asarray(image.convert("RGB").resize((size, size)), dtype=np.float32) / 255.0


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--name", required=True, help="output run id under data/seva-views")
    ap.add_argument("--runs", nargs="+", required=True, help="hop run ids, in trajectory order")
    ap.add_argument("--frames", type=int, default=24)
    ap.add_argument("--anchor", type=Path, help="original reference image")
    ap.add_argument("--max-join-diff", type=float, default=0.03,
                    help="warn when a hop join is not a near-duplicate")
    ap.add_argument("--video-fps", type=float, default=6.0)
    args = ap.parse_args()

    sequence: list[tuple[str, Path]] = []
    joins: list[dict] = []
    for run_id in args.runs:
        frames = load_frames(VIEWS / run_id)
        if not frames:
            raise SystemExit(f"no frames in {VIEWS / run_id}")
        if sequence:
            diff = float(np.abs(thumb(frames[0]) - thumb(sequence[-1][1])).mean())
            joins.append({"from": sequence[-1][0], "to": f"{run_id}:000", "rgbDiff": round(diff, 4)})
            if diff > args.max_join_diff:
                print(f"warning: join {sequence[-1][0]} -> {run_id}:000 diff {diff:.3f}")
            sequence.pop()  # drop the previous hop's final frame; this hop re-emits it
        sequence.extend((f"{run_id}:{p.stem}", p) for p in frames)

    if args.frames > len(sequence):
        raise SystemExit(f"asked for {args.frames} frames but only {len(sequence)} are available")
    picks = np.linspace(0, len(sequence) - 1, args.frames).round().astype(int).tolist()
    if len(set(picks)) != args.frames:
        raise SystemExit("even sampling produced duplicate indices")

    out = VIEWS / args.name
    out.mkdir(parents=True, exist_ok=True)
    for old in out.glob("frame-*.png"):
        old.unlink()
    for index, pick in enumerate(picks):
        shutil.copyfile(sequence[pick][1], out / f"frame-{index:03d}.png")

    if args.anchor:
        shutil.copyfile(args.anchor, out / "anchor.png")
    else:
        for run_id in args.runs:
            anchor = VIEWS / run_id / "anchor.png"
            if anchor.is_file():
                shutil.copyfile(anchor, out / "anchor.png")
                break

    width, height = Image.open(out / "frame-000.png").size
    sources = []
    for run_id in args.runs:
        meta = VIEWS / run_id / "run.json"
        if meta.is_file():
            sources.append(json.loads(meta.read_text(encoding="utf-8")))
    meta = {
        "merged": True,
        "sources": args.runs,
        "hops": sources,
        "joins": joins,
        "sampledFrames": args.frames,
        "sourceFrameCount": len(sequence),
        "picks": [sequence[i][0] for i in picks],
        "frame_width": width,
        "frame_height": height,
    }
    (out / "run.json").write_text(json.dumps(meta, indent=2), encoding="utf-8")

    # Preview video: drift is far easier to judge in motion than in a grid.
    writer = cv2.VideoWriter(
        str(out / "samples-rgb.mp4"), cv2.VideoWriter_fourcc(*"mp4v"), args.video_fps, (width, height)
    )
    for index in range(args.frames):
        writer.write(cv2.imread(str(out / f"frame-{index:03d}.png")))
    writer.release()

    print(json.dumps({
        "out": str(out),
        "frames": args.frames,
        "sourceFrames": len(sequence),
        "joins": joins,
        "size": [width, height],
    }, indent=2))


if __name__ == "__main__":
    main()
