#!/usr/bin/env python3
"""Render the four /generate views with our own SDXL-Turbo on the GPU host.

Usage: gen_views_sdxl.py --prompt "<text>" --outdir <dir> [--size 1024]
Writes front.png / right.png / back.png / left.png and prints GEN_VIEWS_DONE.
"""
import argparse
import json
import os
import time

import torch
from PIL import Image

ANGLES = (
    ("front", "front three-quarter view, showing the subject and its surroundings"),
    ("right", "camera moved around the subject to its right side, about 70 degrees from the front"),
    ("back", "camera moved around the subject to its rear-right, about 145 degrees from the front"),
    ("left", "camera moved around the subject to its left side, about 70 degrees from the front on the other side"),
)

SCENE = (
    "One photographic camera frame of a coherent static physical scene. "
    "Keep the main subject fully in frame with overlap around it. Use stable diffuse "
    "lighting and the same focal length and scale. No montage, labels, or text."
)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--prompt", required=True)
    ap.add_argument("--outdir", required=True)
    ap.add_argument("--size", type=int, default=1024)
    ap.add_argument("--steps", type=int, default=8)
    ap.add_argument("--seed", type=int, default=20261124)
    ap.add_argument("--model", default="/opt/wm/weights/sdxl-turbo")
    args = ap.parse_args()

    os.makedirs(args.outdir, exist_ok=True)
    from diffusers import StableDiffusionXLPipeline

    t0 = time.time()
    pipe = StableDiffusionXLPipeline.from_pretrained(
        args.model, torch_dtype=torch.float16, variant="fp16", use_safetensors=True).to("cuda")
    pipe.set_progress_bar_config(disable=True)

    written = []
    for i, (name, angle) in enumerate(ANGLES):
        prompt = (
            f"Subject and scene: {args.prompt}\n{SCENE}\nCamera: {angle}. "
            f"Same subject, same materials, same lighting as the other views of this scene."
        )
        gen = torch.Generator(device="cuda").manual_seed(args.seed + i)
        img = pipe(prompt=prompt, num_inference_steps=args.steps, guidance_scale=0.0,
                   width=args.size, height=args.size, generator=gen).images[0]
        path = os.path.join(args.outdir, f"{name}.png")
        img.save(path)
        written.append({"angle": name, "file": path, "size": list(img.size)})
        print("wrote", path, flush=True)

    print(json.dumps({"views": written, "seconds": round(time.time() - t0, 1),
                      "vramPeakGB": round(torch.cuda.max_memory_allocated() / 1e9, 2)}))
    print("GEN_VIEWS_DONE")


if __name__ == "__main__":
    main()
