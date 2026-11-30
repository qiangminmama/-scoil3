"""Per-frame fidelity report for one SEVA run: where does the person stop being the person?

Three cheap signals, all measured against frame 000 (the input photo):
  * head width  - width of the hair/face band; the model tends to shrink it while
                  keeping the body wide, which is what makes the figure look squat
  * body width / silhouette area - inflation or slumping of the whole figure
  * face corr    - normalised correlation of the head crop against frame 000. This is a
                  change meter, not an identity check: a real small turn lowers it too.
                  Read it as a rate (compare runs frame by frame), and confirm identity
                  by eye on the filmstrip or with tools/seva/face_identity.py (CLIP).
It also writes a filmstrip of the head of every frame, which is the quickest way to
see identity drift by eye. Local review helper only; never touches the GPU host.

Usage:
  python tools/seva/quality.py data/seva-views/<run> [--json out.json]
  python tools/seva/quality.py data/seva-views/<run>/first-pass/samples-rgb
"""
from __future__ import annotations

import argparse
import json
from pathlib import Path

import numpy as np
from PIL import Image, ImageDraw, ImageFont

_DARK = 720      # hair, skin, trousers
_BODY = 740      # anything that is not the near-white studio background
_HEAD_BAND = 0.19
_FONT = next((p for p in ("C:/Windows/Fonts/msyh.ttc", "C:/Windows/Fonts/simhei.ttf") if Path(p).is_file()), None)


def frames(folder: Path) -> list[Path]:
    numbered = sorted((p for p in folder.glob("*.png") if p.stem.isdigit()), key=lambda p: int(p.stem))
    return numbered or sorted(folder.glob("frame-*.png"))


def _runs(cols: np.ndarray) -> tuple[int, int]:
    """First and last index of the longest contiguous run of True in `cols`."""
    best = (0, -1)
    start = None
    for i, flag in enumerate(list(cols) + [False]):
        if flag and start is None:
            start = i
        elif not flag and start is not None:
            if i - start > best[1] - best[0] + 1:
                best = (start, i - 1)
            start = None
    return best


def head_box(rgb: np.ndarray) -> tuple[int, int, int, int, int, int]:
    """(head_l, head_r, crop_l, crop_r, top, bottom) for the main figure of a frame."""
    dark = rgb.astype(np.int16).sum(axis=2) < _DARK
    rows = np.where(dark.any(axis=1))[0]
    cols = np.where(dark.any(axis=0))[0]
    if not len(rows) or not len(cols):
        return (0, rgb.shape[1] - 1, 0, rgb.shape[1] - 1, 0, rgb.shape[0] - 1)
    left, right = _runs(dark[rows[0]:rows[-1] + 1].any(axis=0))
    height = rows[-1] - rows[0]
    band = dark[rows[0]:rows[0] + int(height * _HEAD_BAND)]
    band_cols = np.where(band.any(axis=0))[0]
    hl, hr = (int(band_cols[0]), int(band_cols[-1])) if len(band_cols) else (left, right)
    pad = int((hr - hl) * 0.25)
    return hl, hr, max(0, hl - pad), min(rgb.shape[1], hr + pad), int(rows[0]), int(rows[0] + int(height * _HEAD_BAND))


def measure(folder: Path) -> tuple[list[dict], list[Image.Image]]:
    files = frames(folder)
    if len(files) < 2:
        raise SystemExit(f"need at least 2 frames under {folder}")
    stats, crops = [], []
    ref_head = ref_width = ref_area = None
    ref_vec = None
    for path in files:
        rgb = np.asarray(Image.open(path).convert("RGB"))
        hl, hr, cl, cr, top, bottom = head_box(rgb)
        head_w = hr - hl
        torso = rgb[top:top + int((bottom - top) / _HEAD_BAND * 0.62)].astype(np.int16).sum(axis=2) < _BODY
        torso_cols = np.where(torso.any(axis=0))[0]
        width = int(torso_cols[-1] - torso_cols[0]) if len(torso_cols) else 0
        area = int(torso.sum())
        crop = Image.fromarray(rgb).crop((cl, max(0, top - int(head_w * 0.08)), cr, bottom))
        crops.append(crop)
        small = np.asarray(crop.convert("L").resize((64, 72), Image.LANCZOS), dtype=np.float32).ravel()
        small -= small.mean()
        if ref_vec is None:
            ref_head, ref_width, ref_area, ref_vec = head_w, width, area, small
        denom = (np.linalg.norm(small) * np.linalg.norm(ref_vec)) or 1.0
        stats.append({
            "frame": int(path.stem) if path.stem.isdigit() else len(stats),
            "headWidth": round(head_w / ref_head, 3),
            "bodyWidth": round(width / ref_width, 3) if ref_width else None,
            "area": round(area / ref_area, 3) if ref_area else None,
            "faceCorr": round(float((small @ ref_vec) / denom), 3),
        })
    return stats, crops


def filmstrip(crops: list[Image.Image], out: Path, tile_w: int = 150, cols: int = 12) -> Path:
    tiles = [c.resize((tile_w, max(1, round(c.height * tile_w / c.width))), Image.LANCZOS) for c in crops]
    tile_h = max(t.height for t in tiles)
    rows = (len(tiles) + cols - 1) // cols
    sheet = Image.new("RGB", (cols * (tile_w + 4), rows * (tile_h + 22)), (25, 25, 25))
    draw = ImageDraw.Draw(sheet)
    font = ImageFont.truetype(_FONT, 15) if _FONT else ImageFont.load_default()
    for i, tile in enumerate(tiles):
        x, y = (i % cols) * (tile_w + 4), (i // cols) * (tile_h + 22)
        sheet.paste(tile, (x, y))
        draw.text((x + 4, y + tile_h + 2), f"{i:03d}", font=font, fill=(255, 210, 120))
    sheet.save(out)
    return out


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("folder", type=Path)
    ap.add_argument("--json", type=Path)
    ap.add_argument("--out", type=Path, help="filmstrip path (default: next to the run)")
    args = ap.parse_args()
    stats, crops = measure(args.folder)
    out = args.out or args.folder.parent / f"look-faces-{args.folder.name}.png"
    filmstrip(crops, out)

    print(f"{args.folder.name}: {len(stats)} frames")
    print("  frame : " + " ".join(f"{s['frame']:>6d}" for s in stats))
    for key in ("headWidth", "bodyWidth", "area", "faceCorr"):
        print(f"  {key:9s}: " + " ".join(f"{(s[key] if s[key] is not None else float('nan')):>6.2f}" for s in stats))
    print(f"  faces -> {out}")
    if args.json:
        args.json.write_text(json.dumps(stats, indent=2), encoding="utf-8")


if __name__ == "__main__":
    main()
