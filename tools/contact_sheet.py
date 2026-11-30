#!/usr/bin/env python3
"""Build a labelled contact sheet from a view directory (for visual review)."""
from __future__ import annotations

import argparse
from pathlib import Path

from PIL import Image, ImageDraw


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--dir", required=True)
    ap.add_argument("--out", required=True)
    ap.add_argument("--cols", type=int, default=5)
    ap.add_argument("--cell", type=int, default=240)
    args = ap.parse_args()

    files = sorted(Path(args.dir).glob("*.png"))
    if not files:
        raise SystemExit("no png files")

    cell, pad = args.cell, 6
    cols = min(args.cols, len(files))
    rows = (len(files) + cols - 1) // cols
    sheet = Image.new("RGB", (cols * (cell + pad) + pad, rows * (cell + pad) + pad), (18, 20, 24))
    draw = ImageDraw.Draw(sheet)

    for i, path in enumerate(files):
        im = Image.open(path)
        if im.mode == "RGBA":
            bg = Image.new("RGB", im.size, (236, 238, 242))
            bg.paste(im, mask=im.split()[3])
            im = bg
        im = im.convert("RGB")
        im.thumbnail((cell, cell))
        x = pad + (i % cols) * (cell + pad)
        y = pad + (i // cols) * (cell + pad)
        sheet.paste(im, (x, y))
        draw.text((x + 4, y + 4), path.stem[:18], fill=(255, 80, 80))

    sheet.save(args.out)
    print(f"{args.out} {sheet.size} from {len(files)} files")


if __name__ == "__main__":
    main()
