"""Downscale a COLMAP-derived camera set and its images, keeping intrinsics consistent.

  python tools/downscale_views.py --prep DIR --images DIR --out DIR --scale 0.5
"""
import argparse
import shutil
from pathlib import Path

import numpy as np
from PIL import Image


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--prep", required=True, help="dir with train/ and holdout/ cameras.npz")
    ap.add_argument("--images", required=True)
    ap.add_argument("--out", required=True)
    ap.add_argument("--scale", type=float, default=0.5)
    args = ap.parse_args()

    prep, images, out = Path(args.prep), Path(args.images), Path(args.out)
    s = args.scale

    for split in ("train", "holdout"):
        src = prep / split
        if not (src / "cameras.npz").is_file():
            continue
        d = out / split
        if d.exists():
            shutil.rmtree(d)
        (d / "views").mkdir(parents=True)
        cams = np.load(src / "cameras.npz", allow_pickle=True)
        names = list(cams["names"])
        for name in names:
            im = Image.open(images / name).convert("RGB")
            w = max(2, int(round(im.width * s)))
            h = max(2, int(round(im.height * s)))
            im.resize((w, h), Image.LANCZOS).save(d / "views" / name, quality=95)
        np.savez(
            d / "cameras.npz",
            poses=cams["poses"],
            focals=cams["focals"] * s,
            pps=cams["pps"] * s,
            sizes=np.stack([np.round(cams["sizes"][:, 0] * s).astype(np.int32),
                            np.round(cams["sizes"][:, 1] * s).astype(np.int32)], 1),
            names=cams["names"],
        )
        if split == "train" and (src / "points.npz").is_file():
            shutil.copy2(src / "points.npz", d / "points.npz")
        print(f"{split}: {len(names)} views -> {w}x{h}")

    print("DOWNSCALE_DONE")


if __name__ == "__main__":
    main()
