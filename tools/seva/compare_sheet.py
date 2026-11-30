"""Side-by-side frame comparison for two SEVA runs (same columns, same scale)."""
from __future__ import annotations

import argparse
from pathlib import Path

from PIL import Image, ImageDraw


def frames(folder: Path) -> list[Path]:
    numbered = sorted((p for p in folder.glob("*.png") if p.stem.isdigit()), key=lambda p: int(p.stem))
    return numbered or sorted(folder.glob("frame-*.png"))


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("runs", nargs="+")
    ap.add_argument("--out", type=Path, required=True)
    ap.add_argument("--tile", type=int, default=220)
    ap.add_argument("--start", type=int, default=0)
    args = ap.parse_args()

    rows = []
    for run in args.runs:
        path = Path(run)
        files = frames(path)
        if not files:
            raise SystemExit(f"no frames in {path}")
        rows.append((path.name, files[args.start:]))
    cols = max(len(files) for _, files in rows)

    label = 18
    sheet = Image.new("RGB", (cols * args.tile, len(rows) * (args.tile + label)), (18, 18, 18))
    draw = ImageDraw.Draw(sheet)
    for row, (name, files) in enumerate(rows):
        for col, file in enumerate(files):
            with Image.open(file) as image:
                image = image.convert("RGB")
                image.thumbnail((args.tile, args.tile))
            x = col * args.tile + (args.tile - image.width) // 2
            y = row * (args.tile + label) + (args.tile - image.height) // 2
            sheet.paste(image, (x, y))
            draw.text((col * args.tile + 3, row * (args.tile + label) + args.tile + 2),
                      file.stem, fill=(255, 210, 120))
        draw.text((3, row * (args.tile + label) + 3), name[:28], fill=(120, 220, 255))
    sheet.save(args.out)
    print(f"wrote {args.out} ({sheet.width}x{sheet.height})")


if __name__ == "__main__":
    main()
