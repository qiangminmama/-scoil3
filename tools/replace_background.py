"""Replace a smooth studio backdrop with the viewer background colour.

The background is modelled as a per-channel plane fitted on the image border.
Foreground pixels keep their colour; background pixels become the viewer's dark
background, so residual backdrop geometry is invisible instead of showing up as
white shells in the 3DGS render.

  python tools/replace_background.py --inp D:/AI/tmp/sv3d_obj --out D:/AI/tmp/sv3d_obj_fg
"""
import argparse
from pathlib import Path

import numpy as np
from PIL import Image, ImageFilter


def fit_plane(px, border=0.06):
    h, w, _ = px.shape
    yy, xx = np.mgrid[0:h, 0:w]
    m = max(2, int(min(h, w) * border))
    edge = np.zeros((h, w), dtype=bool)
    edge[:m, :] = edge[-m:, :] = True
    edge[:, :m] = edge[:, -m:] = True
    xs = xx[edge].astype(np.float64) / w
    ys = yy[edge].astype(np.float64) / h
    A = np.stack([np.ones_like(xs), xs, ys, xs * xs, xs * ys, ys * ys], axis=1)
    model = np.empty_like(px, dtype=np.float64)
    gx, gy = xx / w, yy / h
    G = np.stack([np.ones_like(gx), gx, gy, gx * gx, gx * gy, gy * gy], axis=-1)
    for c in range(3):
        coef, *_ = np.linalg.lstsq(A, px[edge, c].astype(np.float64), rcond=None)
        model[..., c] = G @ coef
    return model


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--inp", required=True)
    ap.add_argument("--out", required=True)
    ap.add_argument("--bg", default="07090d")
    ap.add_argument("--t0", type=float, default=0.035)
    ap.add_argument("--t1", type=float, default=0.095)
    ap.add_argument("--centre-box", type=float, default=0.34)
    ap.add_argument("--contact", default="")
    args = ap.parse_args()

    src = Path(args.inp)
    dst = Path(args.out)
    dst.mkdir(parents=True, exist_ok=True)
    bg = np.array([int(args.bg[i:i + 2], 16) for i in (0, 2, 4)], dtype=np.float64) / 255.0

    files = sorted(f for f in src.glob("frame_*.png") if f.name[6:8].isdigit())
    if not files:
        raise SystemExit(f"no frames in {src}")

    thumbs = []
    for f in files:
        rgb = np.asarray(Image.open(f).convert("RGB"), dtype=np.float64) / 255.0
        model = fit_plane(rgb)
        resid = np.abs(rgb - model).max(axis=2)
        alpha = np.clip((resid - args.t0) / max(args.t1 - args.t0, 1e-6), 0.0, 1.0)

        h, w = alpha.shape
        box = int(min(h, w) * args.centre_box)
        alpha[h // 2 - box // 2:h // 2 + box // 2, w // 2 - box // 2:w // 2 + box // 2] = 1.0

        a_img = Image.fromarray((alpha * 255).astype(np.uint8)).filter(ImageFilter.GaussianBlur(2))
        alpha = np.asarray(a_img, dtype=np.float64) / 255.0
        alpha = np.maximum(alpha, 0.0)

        comp = rgb * alpha[..., None] + bg * (1.0 - alpha[..., None])
        Image.fromarray((np.clip(comp, 0, 1) * 255).astype(np.uint8)).save(dst / f.name)
        thumbs.append(Image.fromarray((np.clip(comp, 0, 1) * 255).astype(np.uint8)).resize((160, 160)))

    if args.contact:
        cols = 7
        rows = (len(thumbs) + cols - 1) // cols
        sheet = Image.new("RGB", (cols * 160, rows * 160), (7, 9, 13))
        for i, t in enumerate(thumbs):
            sheet.paste(t, ((i % cols) * 160, (i // cols) * 160))
        sheet.save(args.contact)

    print({"frames": len(files), "out": str(dst), "bg": args.bg})
    print("BG_DONE")


if __name__ == "__main__":
    main()
