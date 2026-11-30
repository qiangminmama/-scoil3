"""Normalise exposure / white balance across a photo set before 3DGS training.

3DGS fits one radiance field; if the same surface appears at different brightness
in different photos the optimiser splits the difference and everything turns to
grey mush.  This matches each image's per-channel mean/std to the set median,
which is cheap and keeps structure intact.

  python tools/normalize_exposure.py --in DIR --out DIR
"""
import argparse
import json
from pathlib import Path

import numpy as np
from PIL import Image


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--in", dest="src", required=True)
    ap.add_argument("--out", dest="dst", required=True)
    ap.add_argument("--strength", type=float, default=1.0, help="0 = no change, 1 = full match")
    args = ap.parse_args()

    src, dst = Path(args.src), Path(args.dst)
    dst.mkdir(parents=True, exist_ok=True)
    files = sorted(src.glob("*.jpg")) or sorted(src.glob("*.png"))
    if not files:
        raise SystemExit(f"no images in {src}")

    stats = []
    for f in files:
        im = np.asarray(Image.open(f).convert("RGB"), np.float32)
        stats.append((im.reshape(-1, 3).mean(0), im.reshape(-1, 3).std(0)))
    means = np.stack([s[0] for s in stats])
    stds = np.stack([s[1] for s in stats])
    ref_mean = np.median(means, 0)
    ref_std = np.median(stds, 0)
    print(f"{len(files)} images; ref mean {ref_mean.round(1)}, ref std {ref_std.round(1)}")

    for f, (m, s) in zip(files, stats):
        im = np.asarray(Image.open(f).convert("RGB"), np.float32)
        scale = (ref_std / np.maximum(s, 1e-3)) ** args.strength
        shift = (ref_mean - m * scale) * args.strength
        out = np.clip(im * scale + shift, 0, 255).astype(np.uint8)
        Image.fromarray(out).save(dst / f.name, quality=95)

    report = {"images": len(files), "refMean": ref_mean.round(2).tolist(),
              "refStd": ref_std.round(2).tolist(), "strength": args.strength}
    (dst / "normalise.json").write_text(json.dumps(report, indent=2), encoding="utf-8")
    print("NORMALISE_DONE")


if __name__ == "__main__":
    main()
