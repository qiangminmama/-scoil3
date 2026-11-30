"""Quality report for an SV3D orbit: contact sheet + temporal/geometry metrics.

  python tools/sv3d_orbit_report.py --frames D:/AI/tmp/sv3d_576 --ref D:/AI/tmp/hero.png

Metrics
  * per-frame luminance and black-frame flags
  * adjacent-frame PSNR: temporal consistency around the orbit
  * best frame vs the input view (the orbit phase is not guaranteed to start at 0)
  * loop closure: frame 0 vs the last frame (they are one orbit step apart)

The contact sheet is written next to the frames as contact.png.
"""
import argparse
import json
from pathlib import Path

import numpy as np
from PIL import Image, ImageDraw

METRIC_SIZE = 128


def load(path, size=METRIC_SIZE):
    im = Image.open(path).convert("RGB").resize((size, size), Image.LANCZOS)
    return np.asarray(im, dtype=np.float32)


def psnr(a, b):
    mse = float(np.mean((a.astype(np.float64) - b.astype(np.float64)) ** 2))
    return 99.0 if mse <= 1e-9 else float(10 * np.log10(255.0 ** 2 / mse))


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--frames", required=True)
    ap.add_argument("--ref", default="")
    ap.add_argument("--out", default="")
    args = ap.parse_args()

    root = Path(args.frames)
    files = sorted(root.glob("frame_*.png"))
    if not files:
        raise SystemExit(f"no frames in {root}")
    out = Path(args.out) if args.out else root

    arrs = [load(f) for f in files]
    report = {
        "frames": len(files),
        "size": Image.open(files[0]).size,
        "per_frame": [],
        "adjacent_psnr": [],
        "loop_closure_psnr": None,
        "best_frame_vs_ref": None,
    }

    for f, a in zip(files, arrs):
        lum = float(a.mean())
        report["per_frame"].append({
            "frame": f.name,
            "mean_luma": round(lum, 1),
            "std_luma": round(float(a.std()), 1),
            "black": lum < 12.0,
        })
    for i in range(len(arrs) - 1):
        report["adjacent_psnr"].append(round(psnr(arrs[i], arrs[i + 1]), 2))
    report["loop_closure_psnr"] = round(psnr(arrs[0], arrs[-1]), 2)

    if args.ref:
        ref = load(args.ref)
        scores = [psnr(a, ref) for a in arrs]
        best = int(np.argmax(scores))
        report["best_frame_vs_ref"] = {
            "frame": files[best].name,
            "index": best,
            "psnr": round(scores[best], 2),
            "frame0_psnr": round(scores[0], 2),
        }

    adj = report["adjacent_psnr"]
    report["summary"] = {
        "black_frames": [p["frame"] for p in report["per_frame"] if p["black"]],
        "adjacent_psnr_mean": round(float(np.mean(adj)), 2),
        "adjacent_psnr_min": round(float(np.min(adj)), 2),
        "adjacent_below_15": int(sum(1 for v in adj if v < 15.0)),
    }
    (out / "report.json").write_text(json.dumps(report, indent=2), encoding="utf-8")

    # contact sheet: input first, then 21 frames, 7 per row
    cell, cols = 160, 7
    rows = (len(files) + cols - 1) // cols + 1
    sheet = Image.new("RGB", (cols * cell, rows * cell), "white")
    d = ImageDraw.Draw(sheet)
    if args.ref:
        sheet.paste(Image.open(args.ref).convert("RGB").resize((cell, cell), Image.LANCZOS), (0, 0))
        d.text((4, 4), "INPUT", fill="yellow")
    for i, f in enumerate(files):
        x = ((i + 1) % cols) * cell
        y = ((i + 1) // cols) * cell
        sheet.paste(Image.open(f).convert("RGB").resize((cell, cell), Image.LANCZOS), (x, y))
        d.text((x + 4, y + 4), f"f{i}", fill="yellow")
    sheet.save(out / "contact.png")

    print(json.dumps(report["summary"], indent=2), flush=True)
    if report["best_frame_vs_ref"]:
        print("best vs ref:", report["best_frame_vs_ref"], flush=True)
    print("loop closure:", report["loop_closure_psnr"], flush=True)
    print("wrote", out / "report.json", "and", out / "contact.png", flush=True)
    print("REPORT_DONE", flush=True)


if __name__ == "__main__":
    main()
