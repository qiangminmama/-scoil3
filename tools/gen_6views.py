"""Zero123++ : one image -> six consistent views (2x3 grid, 320px tiles).

Requires the custom pipeline code in /opt/wm/src/z123pipeline and the v1.2
weights in /opt/wm/weights/zero123plus-v1.2.
"""
import argparse
import json
import os
import sys
import time

import torch
from PIL import Image

sys.path.insert(0, "/opt/wm/src/z123pipeline")
from pipeline import Zero123PlusPipeline  # noqa: E402

# Zero123++ layout: 2 rows x 3 columns, row-major.
# azimuth order for v1.2: 30, 90, 150 (elev 30) then 210, 270, 330 (elev -20)
VIEW_ORDER = ["az030", "az090", "az150", "az210", "az270", "az330"]


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--hero", required=True)
    ap.add_argument("--outdir", required=True)
    ap.add_argument("--seed", type=int, default=42)
    ap.add_argument("--steps", type=int, default=28)
    ap.add_argument("--guidance", type=float, default=4.0)
    ap.add_argument("--weights", default="/opt/wm/weights/zero123plus-v1.2")
    args = ap.parse_args()

    os.makedirs(args.outdir, exist_ok=True)
    t0 = time.time()
    pipe = Zero123PlusPipeline.from_pretrained(args.weights, torch_dtype=torch.float16)
    pipe.set_progress_bar_config(disable=True)
    pipe.to("cuda")
    print(f"pipeline loaded {time.time()-t0:.1f}s vram {torch.cuda.memory_allocated()/1e9:.2f} GB", flush=True)

    hero = Image.open(args.hero).convert("RGB")
    gen = torch.Generator(device="cuda").manual_seed(args.seed)
    t1 = time.time()
    grid = pipe(
        image=hero,
        prompt="",
        num_inference_steps=args.steps,
        guidance_scale=args.guidance,
        width=640,
        height=960,
        generator=gen,
    ).images[0]
    dt = time.time() - t1
    grid_path = os.path.join(args.outdir, "grid.png")
    grid.save(grid_path)

    w, h = grid.size
    tw, th = w // 2, h // 3  # Zero123++ v1.2 grid is 2 columns x 3 rows
    files = []
    for i, name in enumerate(VIEW_ORDER):
        row, col = divmod(i, 2)
        tile = grid.crop((col * tw, row * th, (col + 1) * tw, (row + 1) * th))
        path = os.path.join(args.outdir, f"view_{i:02d}_{name}.png")
        tile.save(path)
        files.append(os.path.basename(path))

    meta = {
        "hero": os.path.basename(args.hero),
        "grid": "grid.png",
        "views": files,
        "tile": [tw, th],
        "seed": args.seed,
        "steps": args.steps,
        "guidance": args.guidance,
        "seconds": round(dt, 2),
        "vramPeakGB": round(torch.cuda.max_memory_allocated() / 1e9, 2),
    }
    with open(os.path.join(args.outdir, "views.json"), "w", encoding="utf-8") as fh:
        json.dump(meta, fh, ensure_ascii=False, indent=2)
    print(json.dumps(meta, ensure_ascii=False), flush=True)
    print("Z123_DONE", flush=True)


if __name__ == "__main__":
    main()
