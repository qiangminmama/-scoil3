"""Composite a hero image onto a flat grey background for TripoSR --no-remove-bg.

TripoSR's no-rembg path expects a grey backdrop with a well-sized subject; the
background is separated here with the same border-median colour test used
elsewhere in this repo, so no rembg / GitHub download is needed.

  python tools/gray_backdrop.py --image hero.png --out hero_gray.png [--ratio 0.85]
"""
import argparse
from pathlib import Path

import numpy as np
from PIL import Image


def foreground_mask(rgb: np.ndarray, thresh: float = 35.0) -> np.ndarray:
    im = rgb.astype(np.float32)
    border = np.concatenate([
        im[:8].reshape(-1, 3), im[-8:].reshape(-1, 3),
        im[:, :8].reshape(-1, 3), im[:, -8:].reshape(-1, 3),
    ])
    bg = np.median(border, axis=0)
    return np.linalg.norm(im - bg, axis=2) > thresh


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--image", required=True)
    ap.add_argument("--out", required=True)
    ap.add_argument("--ratio", type=float, default=0.85, help="foreground size relative to frame")
    ap.add_argument("--grey", type=int, default=127)
    args = ap.parse_args()

    img = Image.open(args.image).convert("RGB")
    arr = np.asarray(img)
    mask = foreground_mask(arr)
    if mask.mean() < 0.02:
        raise SystemExit("foreground mask is empty; image is probably already flat")

    ys, xs = np.nonzero(mask)
    y0, y1, x0, x1 = ys.min(), ys.max() + 1, xs.min(), xs.max() + 1
    crop = img.crop((int(x0), int(y0), int(x1), int(y1)))
    crop_mask = Image.fromarray((mask[y0:y1, x0:x1] * 255).astype(np.uint8))

    side = int(max(crop.width, crop.height) / args.ratio)
    canvas = Image.new("RGB", (side, side), (args.grey, args.grey, args.grey))
    ox, oy = (side - crop.width) // 2, (side - crop.height) // 2
    canvas.paste(crop, (ox, oy), crop_mask)
    canvas.save(args.out)
    print(f"saved {args.out} {canvas.size}, foreground ratio {max(crop.width, crop.height)/side:.2f}")


if __name__ == "__main__":
    main()
