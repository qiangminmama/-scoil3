#!/usr/bin/env python3
"""Generate foreground masks for SV3D frames with rembg's U2Net ONNX model.

The model file is already on disk (downloaded from hf-mirror), so we bypass
rembg's pooch download and point the session at the local file.
"""
import argparse
import os
from pathlib import Path

import numpy as np
import onnxruntime as ort
from PIL import Image, ImageFilter
from rembg.sessions.u2net import U2netSession


def make_session(model_path: str) -> U2netSession:
    U2netSession.download_models = classmethod(lambda cls, *a, **k: model_path)
    opts = ort.SessionOptions()
    opts.intra_op_num_threads = max(1, min(8, os.cpu_count() or 1))
    return U2netSession("u2net", opts)


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--frames", required=True)
    ap.add_argument("--out", required=True)
    ap.add_argument("--model", default="/root/.u2net/u2net.onnx")
    ap.add_argument("--blur", type=float, default=1.5)
    ap.add_argument("--contact", default="")
    args = ap.parse_args()

    src = Path(args.frames)
    dst = Path(args.out)
    dst.mkdir(parents=True, exist_ok=True)
    files = sorted(p for p in src.glob("frame_*.png") if p.name[6:8].isdigit())
    if not files:
        raise SystemExit(f"no frames in {src}")

    sess = make_session(args.model)
    tiles = []
    for i, f in enumerate(files):
        img = Image.open(f).convert("RGB")
        mask = sess.predict(img)[0]
        # drop isolated specks, then feather the silhouette
        mask = mask.filter(ImageFilter.MedianFilter(3))
        mask = mask.filter(ImageFilter.GaussianBlur(args.blur))
        mask.save(dst / f.name)
        a = np.asarray(mask, dtype=np.uint8)
        rgb = np.asarray(img, dtype=np.uint8)
        red = rgb.copy()
        red[..., 0] = 255
        red[..., 1] = (red[..., 1] * 0.3).astype(np.uint8)
        red[..., 2] = (red[..., 2] * 0.3).astype(np.uint8)
        over = (rgb * (1 - a[..., None] / 255.0) + red * (a[..., None] / 255.0)).astype(np.uint8)
        tiles.append(Image.fromarray(over).resize((200, 200)))
        print(f"{f.name} fg={float((a > 127).mean()):.3f} mean={float(a.mean()):.1f}", flush=True)

    if args.contact:
        cols = 7
        rows = (len(tiles) + cols - 1) // cols
        sheet = Image.new("RGB", (cols * 200, rows * 200), (0, 0, 0))
        for i, t in enumerate(tiles):
            sheet.paste(t, ((i % cols) * 200, (i // cols) * 200))
        sheet.save(args.contact)
    print("MASKS_DONE", flush=True)


if __name__ == "__main__":
    main()
