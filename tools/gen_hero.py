"""Generate one hero image from a prompt with SDXL-Turbo.

--style picks the framing template. The old code appended a product-shot
suffix ("single subject, isolated on a plain white background") to every
prompt, which fought the scene suffix added by the pipeline and turned
scene prompts into object studio shots. Scenes and objects now get
separate, non-contradictory templates.
"""
import argparse
import json
import os

import torch
from diffusers import StableDiffusionXLPipeline

STYLE_SUFFIX = {
    "scene": (
        "wide establishing shot, natural lighting, photorealistic, rich detail, "
        "35mm lens, sharp focus"
    ),
    "object": (
        "single subject, centred, isolated on a plain white background, "
        "studio product photography, even soft lighting, full object visible, sharp focus"
    ),
}
STYLE_NEGATIVE = {
    "scene": "text, watermark, logo, blurry, low quality, distorted, deformed, "
             "multiple subjects, collage, split screen, cropped",
    "object": "multiple objects, cropped, out of frame, text, watermark, blurry, deformed",
}


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--prompt", required=True)
    ap.add_argument("--out", required=True)
    ap.add_argument("--seed", type=int, default=20261118)
    ap.add_argument("--size", type=int, default=768)
    ap.add_argument("--steps", type=int, default=6)
    ap.add_argument("--style", choices=sorted(STYLE_SUFFIX), default="scene",
                    help="framing template: scene (landscape) or object (white-background)")
    ap.add_argument("--model", default="/opt/wm/weights/sdxl-turbo")
    args = ap.parse_args()

    pipe = StableDiffusionXLPipeline.from_pretrained(
        args.model, torch_dtype=torch.float16, variant="fp16", use_safetensors=True
    )
    pipe.to("cuda")
    pipe.set_progress_bar_config(disable=True)

    full = f"{args.prompt}, {STYLE_SUFFIX[args.style]}"
    gen = torch.Generator(device="cuda").manual_seed(args.seed)
    image = pipe(
        prompt=full,
        negative_prompt=STYLE_NEGATIVE[args.style],
        num_inference_steps=args.steps,
        guidance_scale=0.0,
        width=args.size,
        height=args.size,
        generator=gen,
    ).images[0]

    os.makedirs(os.path.dirname(args.out), exist_ok=True)
    image.save(args.out)
    print(json.dumps({
        "out": args.out,
        "prompt": full,
        "seed": args.seed,
        "steps": args.steps,
        "size": args.size,
        "vramPeakGB": round(torch.cuda.max_memory_allocated() / 1e9, 2),
    }, ensure_ascii=False))
    print("HERO_DONE")


if __name__ == "__main__":
    main()
