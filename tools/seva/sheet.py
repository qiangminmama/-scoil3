"""Build a labelled contact sheet (and optional zoom crops) from a SEVA frame folder.

Local review helper only; it never touches the GPU host.

Usage:
  python tools/seva/sheet.py data/seva-views/<run> --out sheet.png --cols 8
  python tools/seva/sheet.py data/seva-views/<run> --crop 0.55,0.35,0.25,0.35 --zoom 3
      --crop is x,y,w,h in fractions of the frame; every frame is cropped to the
      same window so a defect at a fixed body location is easy to compare.
"""
from __future__ import annotations

import argparse
from pathlib import Path

from PIL import Image, ImageDraw


def frames(folder: Path) -> list[Path]:
    numbered = sorted(p for p in folder.glob("*.png") if p.stem.isdigit())
    if numbered:
        return numbered
    return sorted(folder.glob("frame-*.png"))


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("folder", type=Path)
    ap.add_argument("--out", type=Path)
    ap.add_argument("--cols", type=int, default=8)
    ap.add_argument("--tile", type=int, default=260)
    ap.add_argument("--crop", help="x,y,w,h as fractions, e.g. 0.55,0.35,0.25,0.35")
    ap.add_argument("--zoom", type=int, default=1, help="repeat crop this many times larger")
    args = ap.parse_args()

    files = frames(args.folder)
    if not files:
        raise SystemExit(f"no numbered PNG frames under {args.folder}")
    out = args.out or (args.folder.parent / (args.folder.name + "-sheet.png"))
    cols = max(1, min(args.cols, len(files)))
    rows = (len(files) + cols - 1) // cols

    crop = None
    if args.crop:
        crop = [float(v) for v in args.crop.split(",")]
        if len(crop) != 4:
            raise SystemExit("--crop expects x,y,w,h fractions")

    label = 16
    sheet = Image.new("RGB", (cols * args.tile, rows * (args.tile + label)), (20, 20, 20))
    draw = ImageDraw.Draw(sheet)
    for index, path in enumerate(files):
        with Image.open(path) as image:
            image = image.convert("RGB")
            if crop:
                x, y, w, h = crop
                box = (
                    int(x * image.width), int(y * image.height),
                    int((x + w) * image.width), int((y + h) * image.height),
                )
                image = image.crop(box)
            image.thumbnail((args.tile, args.tile))
            if args.zoom > 1:
                image = image.resize(
                    (image.width * args.zoom, image.height * args.zoom), Image.LANCZOS
                )
                image.thumbnail((args.tile, args.tile))
        col, row = index % cols, index // cols
        x0 = col * args.tile + (args.tile - image.width) // 2
        y0 = row * (args.tile + label) + (args.tile - image.height) // 2
        sheet.paste(image, (x0, y0))
        draw.text((col * args.tile + 4, row * (args.tile + label) + args.tile + 2),
                  path.stem, fill=(255, 210, 120))
    sheet.save(out)
    print(f"{len(files)} frames -> {out} ({sheet.width}x{sheet.height})")


if __name__ == "__main__":
    main()
