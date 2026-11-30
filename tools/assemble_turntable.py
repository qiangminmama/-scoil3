"""Assemble chained SEVA hops into one evenly spaced 24-frame turntable.

Each hop is a separate SEVA run whose first frame is the previous hop's last
frame, so the raw concatenation contains duplicate seam frames and a doubled
frame rate. This picks an even subset across the whole arc and writes it with
sequential names, plus a contact sheet for eyeballing.

Usage:
    python tools/assemble_turntable.py out_dir --hop dir1 --hop dir2 --count 24
"""
from __future__ import annotations

import argparse
from pathlib import Path

from PIL import Image, ImageDraw


def frames_of(directory: Path) -> list[Path]:
    return sorted(p for p in directory.glob("*.png") if p.stem.isdigit())


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("out_dir", type=Path)
    ap.add_argument("--hop", action="append", required=True, type=Path,
                    help="one hop's frame directory, in arc order")
    ap.add_argument("--count", type=int, default=24)
    ap.add_argument("--drop-first", action="append", default=[],
                    help="hop index whose first frame duplicates the previous hop's last")
    args = ap.parse_args()

    drop = {int(i) for i in args.drop_first}
    pool: list[Path] = []
    for i, hop in enumerate(args.hop):
        files = frames_of(hop)
        if not files:
            raise SystemExit(f"no frames in {hop}")
        pool.extend(files[1:] if i in drop else files)

    if len(pool) < args.count:
        raise SystemExit(f"only {len(pool)} frames available, need {args.count}")

    # Even spacing across the pool, endpoints included.
    step = (len(pool) - 1) / (args.count - 1)
    picked = [pool[round(i * step)] for i in range(args.count)]

    args.out_dir.mkdir(parents=True, exist_ok=True)
    for i, src in enumerate(picked):
        Image.open(src).convert("RGB").save(args.out_dir / f"{i:03d}.png")
    print(f"wrote {args.count} frames to {args.out_dir} from {len(pool)} candidates")

    cell, pad, cols = 240, 4, 8
    with Image.open(picked[0]) as first:
        ar = first.size[0] / first.size[1]
    cw = int(cell * ar)
    rows = (args.count + cols - 1) // cols
    sheet = Image.new("RGB", (cols * (cw + pad) + pad, rows * (cell + 18) + pad), (16, 18, 22))
    draw = ImageDraw.Draw(sheet)
    for i, path in enumerate(picked):
        img = Image.open(path).convert("RGB").resize((cw, cell))
        x = pad + (i % cols) * (cw + pad)
        y = pad + (i // cols) * (cell + 18)
        sheet.paste(img, (x, y))
        draw.text((x + 2, y + cell + 2), f"{i:02d}", fill=(255, 120, 120))
    out_sheet = args.out_dir.with_suffix(".png")
    sheet.save(out_sheet)
    print(f"sheet: {out_sheet} {sheet.size}")


if __name__ == "__main__":
    main()
