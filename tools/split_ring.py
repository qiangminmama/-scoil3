"""Split an SV3D ring into train / holdout views for honest evaluation.

  python tools/split_ring.py --prep /opt/wm/out/ring1-prep --frames /opt/wm/data/ring1 \
      --out /opt/wm/out/ring1-split --holdout 0,5,10,15
"""
import argparse
import json
import shutil
from pathlib import Path

import numpy as np


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--prep", required=True, help="dir with cameras.npz / points.npz")
    ap.add_argument("--frames", required=True)
    ap.add_argument("--out", required=True)
    ap.add_argument("--holdout", default="0,5,10,15")
    args = ap.parse_args()

    hold = sorted({int(x) for x in args.holdout.split(",")})
    prep = Path(args.prep)
    frames = Path(args.frames)
    out = Path(args.out)

    cams = np.load(prep / "cameras.npz", allow_pickle=True)
    names = list(cams["names"])
    n = len(names)
    train_idx = [i for i in range(n) if i not in set(hold)]

    for split, idx in (("train", train_idx), ("holdout", hold)):
        d = out / split
        if d.exists():
            shutil.rmtree(d)
        (d / "views").mkdir(parents=True)
        for i in idx:
            shutil.copy2(frames / names[i], d / "views" / names[i])
        np.savez(
            d / "cameras.npz",
            poses=cams["poses"][idx], focals=cams["focals"][idx],
            pps=cams["pps"][idx], sizes=cams["sizes"][idx],
            names=np.array([names[i] for i in idx]),
        )
        if split == "train":
            shutil.copy2(prep / "points.npz", d / "points.npz")

    meta = {"total": n, "holdout": hold, "train": train_idx,
            "trainViews": len(train_idx), "holdoutViews": len(hold)}
    (out / "split.json").write_text(json.dumps(meta, indent=2), encoding="utf-8")
    print(json.dumps(meta))
    print("SPLIT_DONE")


if __name__ == "__main__":
    main()
