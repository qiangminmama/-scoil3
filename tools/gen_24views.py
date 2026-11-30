#!/usr/bin/env python3
"""Generate 24 orbit views (3 elevations x 8 azimuths) of ONE prompt with SDXL.

Every prompt states: camera azimuth + elevation + which faces newly become
visible, always relative to the same front reference, so the set is as close to
a real orbit as a text-to-image model can produce.
"""
import argparse
import json
import math
import os

import torch

ELEVS = [10, 40, 70]
AZS = [0, 45, 90, 135, 180, 225, 270, 315]


def angle_text(elev: int, az: int) -> str:
    if az == 0:
        side = "front view, camera directly in front of the subject"
    elif az == 45:
        side = "front-right three-quarter view, camera moved 45 degrees to the right"
    elif az == 90:
        side = "right side view, camera moved 90 degrees to the right of the front"
    elif az == 135:
        side = "rear-right view, camera moved 135 degrees around to the right"
    elif az == 180:
        side = "rear view, camera directly behind the subject, opposite the front"
    elif az == 225:
        side = "rear-left view, camera moved 225 degrees around, behind and to the left"
    elif az == 270:
        side = "left side view, camera moved 90 degrees to the left of the front"
    else:
        side = "front-left three-quarter view, camera moved 45 degrees to the left"
    if elev <= 20:
        height = "eye-level camera, horizon near the middle of the frame"
        newfaces = "the same side surfaces as the front reference"
    elif elev <= 50:
        height = "camera raised about 40 degrees above the ground, looking slightly down"
        newfaces = "the top rim and a strip of the upper surfaces that the front view could not show"
    else:
        height = "camera high above, looking down about 70 degrees"
        newfaces = "the whole top surface and a large area of the ground around the subject"
    return f"{side}; {height}. Newly visible: {newfaces}."


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--prompt", required=True)
    ap.add_argument("--outdir", required=True)
    ap.add_argument("--size", type=int, default=1024)
    ap.add_argument("--steps", type=int, default=8)
    ap.add_argument("--seed", type=int, default=20261126)
    ap.add_argument("--model", default="/opt/wm/weights/sdxl-turbo")
    args = ap.parse_args()

    os.makedirs(args.outdir, exist_ok=True)
    from diffusers import StableDiffusionXLPipeline

    pipe = StableDiffusionXLPipeline.from_pretrained(
        args.model, torch_dtype=torch.float16, variant="fp16", use_safetensors=True).to("cuda")
    pipe.set_progress_bar_config(disable=True)

    scene = (
        f"Subject and scene: {args.prompt}\n"
        "One photographic frame of a coherent static physical scene, same subject, same materials, "
        "same lighting and same scale in every view. No montage, no labels, no text."
    )
    views = []
    for elev in ELEVS:
        for az in AZS:
            prompt = f"{scene}\nCamera: {angle_text(elev, az)}"
            gen = torch.Generator(device="cuda").manual_seed(args.seed + elev * 100 + az)
            img = pipe(prompt=prompt, num_inference_steps=args.steps, guidance_scale=0.0,
                       width=args.size, height=args.size, generator=gen).images[0]
            name = f"e{elev:02d}_a{az:03d}.png"
            img.save(os.path.join(args.outdir, name))
            views.append({"file": name, "elevationDeg": elev, "azimuthDeg": az, "prompt": prompt})
            print("wrote", name, flush=True)

    json.dump({"prompt": args.prompt, "views": views},
              open(os.path.join(args.outdir, "angles.json"), "w"), ensure_ascii=False, indent=2)
    print(json.dumps({"count": len(views), "size": args.size,
                      "vramGB": round(torch.cuda.max_memory_allocated() / 1e9, 2)}))
    print("GEN24_DONE")


if __name__ == "__main__":
    main()
