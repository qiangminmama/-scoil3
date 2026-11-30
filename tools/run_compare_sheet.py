"""Build a row-per-run contact sheet so SEVA parameter sets can be compared.

Each row is one run; columns are frames in trajectory order. The frame where a
run starts ghosting is immediately visible as the dark "second copy" behind the
subject, and rows line up at the same column because every run emits the same
number of frames.

Usage:
    python tools/run_compare_sheet.py out.png runA=dirA runB=dirB --cell 160
"""
from __future__ import annotations

import argparse
from pathlib import Path

from PIL import Image, ImageDraw

LABEL_W = 130
PAD = 4


def frames_of(directory: Path) -> list[Path]:
    numbered = sorted(p for p in directory.glob("*.png") if p.stem.isdigit())
    if numbered:
        return numbered
    return sorted(directory.glob("frame-*.png"))


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("out", type=Path)
    ap.add_argument("runs", nargs="+", help="label=directory")
    ap.add_argument("--cell", type=int, default=160)
    ap.add_argument("--max-frames", type=int, default=0)
    args = ap.parse_args()

    rows = []
    for spec in args.runs:
        label, _, directory = spec.partition("=")
        files = frames_of(Path(directory))
        if args.max_frames:
            files = files[: args.max_frames]
        if not files:
            raise SystemExit(f"no frames in {directory}")
        rows.append((label, files))

    cols = max(len(f) for _, f in rows)
    cell = args.cell
    header = 18
    width = LABEL_W + cols * (cell + PAD) + PAD
    height = header + len(rows) * (cell + PAD) + PAD
    sheet = Image.new("RGB", (width, height), (16, 18, 22))
    draw = ImageDraw.Draw(sheet)

    for c in range(cols):
        draw.text((LABEL_W + c * (cell + PAD) + 2, 3), f"{c:02d}", fill=(120, 130, 145))

    for r, (label, files) in enumerate(rows):
        y = header + r * (cell + PAD)
        draw.text((4, y + cell // 2), label[:18], fill=(235, 120, 120))
        for c, path in enumerate(files):
            with Image.open(path) as img:
                img = img.convert("RGB")
                img.thumbnail((cell, cell))
            x = LABEL_W + c * (cell + PAD)
            sheet.paste(img, (x, y))

    args.out.parent.mkdir(parents=True, exist_ok=True)
    sheet.save(args.out)
    print(f"{args.out} {sheet.size} rows={len(rows)} cols={cols}")


if __name__ == "__main__":
    main()
