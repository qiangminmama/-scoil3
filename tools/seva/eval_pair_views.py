"""Score generated views against the real photos taken from the same cameras.

Usage:
  python tools/seva/eval_pair_views.py --scene <scene dir> --out <report dir> \
      --run <label>=<frames dir> [--run <label>=<frames dir> ...]

The scene dir is what build_pair_scene.py wrote: gt/tNN.png are the real photos
and selection.json gives each target's bearing from the front reference. For every
run and target this reports PSNR (raw, and after a per-channel affine colour match
so that exposure differences between real photos do not dominate) and SSIM, then
averages them by how far around the scene the camera is.

Pixel scores did not separate anything on the courthouse scene: two real photos
taken 14 degrees apart score like unrelated images (0.10 layout SSIM, 12.4 dB)
because windows, bricks and branches never line up. Prefer clip_retrieval_a.py
for judging whether a view shows the right thing; use this for its contact sheet.
"""
from __future__ import annotations

import argparse
import json
from pathlib import Path

import cv2
import numpy as np

WINDOW = cv2.getGaussianKernel(11, 1.5) @ cv2.getGaussianKernel(11, 1.5).T


def ssim(a, b):
    c1, c2 = (0.01 * 255) ** 2, (0.03 * 255) ** 2
    mu_a, mu_b = (cv2.filter2D(x, -1, WINDOW, borderType=cv2.BORDER_REPLICATE) for x in (a, b))
    var_a = cv2.filter2D(a * a, -1, WINDOW, borderType=cv2.BORDER_REPLICATE) - mu_a ** 2
    var_b = cv2.filter2D(b * b, -1, WINDOW, borderType=cv2.BORDER_REPLICATE) - mu_b ** 2
    cov = cv2.filter2D(a * b, -1, WINDOW, borderType=cv2.BORDER_REPLICATE) - mu_a * mu_b
    num = (2 * mu_a * mu_b + c1) * (2 * cov + c2)
    den = (mu_a ** 2 + mu_b ** 2 + c1) * (var_a + var_b + c2)
    return float(num.mean() / den.mean())


def psnr(a, b):
    mse = float(np.mean((a.astype(np.float64) - b.astype(np.float64)) ** 2))
    return 10 * np.log10(255.0 ** 2 / max(mse, 1e-10))


def colour_match(generated, truth):
    """Map each generated channel onto the photo's channel with a least-squares affine fit."""
    out = generated.astype(np.float64).copy()
    for c in range(3):
        x = generated[..., c].astype(np.float64).ravel()
        y = truth[..., c].astype(np.float64).ravel()
        slope, intercept = np.polyfit(x, y, 1)
        out[..., c] = slope * out[..., c] + intercept
    return np.clip(out, 0, 255).astype(np.uint8)


def grey(image):
    return cv2.cvtColor(image, cv2.COLOR_BGR2GRAY).astype(np.float32)


def layout_ssim(a, b, side=64):
    """Structure similarity of the big shapes only.

    The second pass works from a coarse plan unless the real photos are in the
    forward, so pixel-level scores stay near the floor even when a facade is
    placed correctly. Shrinking first keeps walls, doors, sky and trees and
    drops the detail the model re-invents.
    """
    small = lambda image: cv2.resize(grey(image), (side, side), interpolation=cv2.INTER_AREA)
    return ssim(small(a), small(b))


def band(azimuth):
    far = abs(azimuth)
    return "front (0-60)" if far <= 60 else "sides (60-120)" if far <= 120 else "back (120-180)"


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--scene", required=True)
    ap.add_argument("--out", required=True)
    ap.add_argument("--run", action="append", default=[], help="<label>=<frames dir>")
    args = ap.parse_args()

    scene, out = Path(args.scene), Path(args.out)
    out.mkdir(parents=True, exist_ok=True)
    selection = json.loads((scene / "selection.json").read_text(encoding="utf-8"))
    targets = sorted(selection["targets"], key=lambda t: abs(t["azimuth_deg"]))
    runs = [dict(label=r.split("=", 1)[0], dir=Path(r.split("=", 1)[1])) for r in args.run]

    rows = []
    for run in runs:
        for target in targets:
            # Frames are numbered in the scene's target order; `targets` here is re-sorted for display.
            k = int(Path(target["file"]).stem[1:])
            generated = cv2.imread(str(run["dir"] / f"{k:03d}.png"))
            truth = cv2.imread(str(scene / target["file"]))
            if generated is None or generated.shape != truth.shape:
                raise SystemExit(f"{run['label']}: frame {k} missing or not {truth.shape[:2]}")
            matched = colour_match(generated, truth)
            mirrored = layout_ssim(matched, truth[:, ::-1])
            placed = layout_ssim(matched, truth)
            rows.append({
                "run": run["label"], "frame": k, "azimuth_deg": target["azimuth_deg"], "photo": target["photo"],
                "band": band(target["azimuth_deg"]),
                "psnr": round(psnr(generated, truth), 2), "psnr_colour_matched": round(psnr(matched, truth), 2),
                "ssim": round(ssim(grey(generated), grey(truth)), 4), "ssim_colour_matched": round(ssim(grey(matched), grey(truth)), 4),
                "layout_ssim": round(placed, 4), "layout_ssim_vs_mirrored_photo": round(mirrored, 4),
                "looks_mirrored": bool(mirrored > placed + 0.02),
            })

    summary = {}
    for run in runs:
        for name in ("all", "front (0-60)", "sides (60-120)", "back (120-180)"):
            subset = [r for r in rows if r["run"] == run["label"] and (name == "all" or r["band"] == name)]
            if subset:
                summary.setdefault(run["label"], {})[name] = {
                    "views": len(subset),
                    "psnr_colour_matched": round(float(np.mean([r["psnr_colour_matched"] for r in subset])), 2),
                    "psnr": round(float(np.mean([r["psnr"] for r in subset])), 2),
                    "ssim_colour_matched": round(float(np.mean([r["ssim_colour_matched"] for r in subset])), 4),
                    "ssim": round(float(np.mean([r["ssim"] for r in subset])), 4),
                    "layout_ssim": round(float(np.mean([r["layout_ssim"] for r in subset])), 4),
                    "looks_mirrored": sum(r["looks_mirrored"] for r in subset),
                }
    (out / "scores.json").write_text(json.dumps({"summary": summary, "views": rows}, indent=1), encoding="utf-8")
    print(json.dumps(summary, indent=1))

    # One row per target, bearings increasing away from the front photo.
    cell, pad, head = 230, 4, 20
    cols = 1 + len(runs)
    sheet = np.full((head + len(targets) * (cell + pad) + pad, cols * (cell + pad) + pad, 3), 22, np.uint8)
    for c, title in enumerate(["real photo"] + [f"{r['label']}" for r in runs]):
        cv2.putText(sheet, title, (pad + c * (cell + pad) + 4, 14), cv2.FONT_HERSHEY_SIMPLEX, 0.5, (255, 220, 120), 1, cv2.LINE_AA)
    for row, target in enumerate(targets):
        y = head + row * (cell + pad)
        k = next(r["frame"] for r in rows if r["photo"] == target["photo"])
        tiles = [cv2.imread(str(scene / target["file"]))] + [cv2.imread(str(run["dir"] / f"{k:03d}.png")) for run in runs]
        for c, tile in enumerate(tiles):
            tile = cv2.resize(tile, (cell, cell), interpolation=cv2.INTER_AREA)
            x = pad + c * (cell + pad)
            sheet[y:y + cell, x:x + cell] = tile
            score = "" if c == 0 else f"  {rows[(c - 1) * len(targets) + row]['psnr_colour_matched']:.1f}dB/{rows[(c - 1) * len(targets) + row]['ssim_colour_matched']:.2f}"
            cv2.putText(sheet, f"{target['azimuth_deg']:+.0f} deg{score}", (x + 4, y + cell - 6),
                        cv2.FONT_HERSHEY_SIMPLEX, 0.45, (255, 255, 255), 1, cv2.LINE_AA)
    cv2.imwrite(str(out / "compare.jpg"), sheet)
    print("written", out / "scores.json", "and", out / "compare.jpg")


if __name__ == "__main__":
    main()
