"""Visual diagnostic for one view pair: what the reprojection gate sees.

Writes a 2x2 figure:
  A              view A as produced
  B              view B as produced (drawn from the same fixture)
  A warped to B  view A forward-projected with A's depth and the two poses
  |warp - B| xN  disagreement, amplified, with the metric values in the header

Where the two views disagree about geometry, the difference panel lights up.

  python tools/gate_diagnostic_figure.py --views <dir> --pair 2 3 --out fig.png
"""
import argparse
import json
import sys
from pathlib import Path

import numpy as np
from PIL import Image, ImageDraw, ImageFont

sys.path.insert(0, str(Path(__file__).resolve().parent))
from consistency_gate import ncc_arrays  # noqa: E402
from depth_warp_views import warp_view  # noqa: E402
from reprojection_check import grey, relative  # noqa: E402

PANEL = 384
PAD = 10
HEADER = 84


def font(size):
    for name in ("consola.ttf", "arial.ttf", "segoeui.ttf"):
        p = Path("C:/Windows/Fonts") / name
        if p.exists():
            return ImageFont.truetype(str(p), size)
    return ImageFont.load_default()


def load(folder, name):
    img = np.asarray(Image.open(folder / f"{name}.png").convert("RGB"))
    depth = np.load(folder / f"{name}.npy").astype(np.float32)
    return img, depth


def heat(diff, amp):
    """Greyscale disagreement -> orange heat map."""
    v = np.clip(diff * amp, 0, 1)
    r = (255 * np.clip(v * 2.2, 0, 1)).astype(np.uint8)
    g = (255 * np.clip(v * 2.2 - 0.9, 0, 1)).astype(np.uint8)
    b = (255 * np.clip(v * 2.2 - 1.9, 0, 1)).astype(np.uint8)
    return np.dstack([r, g, b])


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--views", required=True)
    ap.add_argument("--pair", nargs=2, type=int, required=True)
    ap.add_argument("--out", required=True)
    ap.add_argument("--amp", type=float, default=6.0,
                    help="amplification for the difference panel")
    ap.add_argument("--title", default=None)
    args = ap.parse_args()

    folder = Path(args.views)
    spec = json.loads((folder / "poses.json").read_text(encoding="utf-8"))
    K = (float(spec["fx"]), float(spec["fy"]), float(spec["cx"]), float(spec["cy"]))
    ia, ib = args.pair
    va, vb = spec["views"][ia], spec["views"][ib]
    img_a, depth_a = load(folder, va["name"])
    img_b, depth_b = load(folder, vb["name"])

    R, t = relative(np.asarray(va["R"]), np.asarray(va["t"]),
                    np.asarray(vb["R"]), np.asarray(vb["t"]))
    warped, mask = warp_view(img_a, depth_a, K, R, t)
    diff = np.abs(grey(warped) - grey(img_b)) / 255.0
    diff[~mask] = 0.0

    wa = grey(warped)[mask]
    gb = grey(img_b)[mask]
    repro_ncc = ncc_arrays(wa, gb)[0]
    mae = float(np.abs(wa - gb).mean() / 255.0)
    pair_ncc = ncc_arrays(grey(img_a), grey(img_b))[0]

    panels = [
        ("A: %s" % va["name"], img_a),
        ("B: %s" % vb["name"], img_b),
        ("A warped into B (A's depth, both poses)", warped),
        ("|warp - B| x%.0f   coverage %.0f%%" % (args.amp, 100 * mask.mean()),
         heat(diff, args.amp)),
    ]
    w = PANEL * 2 + PAD * 3
    h = HEADER + (PANEL + 26 + PAD) * 2 + PAD
    canvas = Image.new("RGB", (w, h), (18, 18, 20))
    draw = ImageDraw.Draw(canvas)

    title = args.title or "reprojection gate"
    draw.text((PAD, 8), title, fill=(235, 235, 235), font=font(18))
    draw.text((PAD, 32),
              "pair NCC %.3f     reprojection NCC %.3f     MAE %.4f" %
              (pair_ncc, repro_ncc, mae),
              fill=(200, 200, 200), font=font(15))
    verdict = "pass" if repro_ncc >= 0.90 else ("warn" if repro_ncc >= 0.85 else "fail")
    colour = {"pass": (110, 210, 130), "warn": (235, 190, 90),
              "fail": (235, 105, 95)}[verdict]
    draw.text((PAD, 54), "verdict: %s   (thresholds pass>=0.90, warn>=0.85)" % verdict,
              fill=colour, font=font(15))

    for i, (label, arr) in enumerate(panels):
        col, row = i % 2, i // 2
        x = PAD + col * (PANEL + PAD)
        y = HEADER + row * (PANEL + 26 + PAD)
        img = Image.fromarray(arr.astype(np.uint8))
        if img.size != (PANEL, PANEL):
            img = img.resize((PANEL, PANEL), Image.LANCZOS)
        canvas.paste(img, (x, y))
        draw.rectangle([x - 1, y - 1, x + PANEL, y + PANEL], outline=(70, 70, 76))
        draw.text((x, y + PANEL + 5), label, fill=(190, 190, 190), font=font(13))

    out = Path(args.out)
    out.parent.mkdir(parents=True, exist_ok=True)
    canvas.save(out)
    print("FIGURE_DONE", out, "pair_ncc", round(pair_ncc, 4),
          "repro_ncc", round(repro_ncc, 4), "mae", round(mae, 4), "verdict", verdict)


if __name__ == "__main__":
    main()
