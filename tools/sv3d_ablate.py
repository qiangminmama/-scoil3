"""Conditioning ablation for SV3D-u.

Runs the same 4-step sampling three times at low resolution:
  A: real image latent + real CLIP embedding   (should look like the input)
  B: zero image latent + real CLIP embedding
  C: real image latent + zero CLIP embedding

If A/B/C are identical, the conditioning is inert (wrong signature or a broken
conversion). If they differ, conditioning works and the remaining gap is
step count / resolution.
"""
import argparse
import importlib.util
import json
import struct
from pathlib import Path

import numpy as np
import torch
from diffusers import AutoencoderKL, EulerDiscreteScheduler, UNetSpatioTemporalConditionModel
from PIL import Image
from transformers import CLIPImageProcessor, CLIPVisionModelWithProjection

HERE = Path(__file__).resolve().parent
_spec = importlib.util.spec_from_file_location("sv3d_convert_all", HERE / "sv3d_convert_all.py")
conv = importlib.util.module_from_spec(_spec)
_spec.loader.exec_module(conv)

DTYPES = {"F16": np.float16, "F32": np.float32}


def load_strict(module, path):
    with open(path, "rb") as fh:
        n = struct.unpack("<Q", fh.read(8))[0]
        header = json.loads(fh.read(n).decode("utf-8"))
        base = 8 + n
        header.pop("__metadata__", None)
        target = module.state_dict()
        with torch.no_grad():
            for name, info in header.items():
                if name not in target:
                    raise RuntimeError(f"unexpected key {name}")
                start, end = info["data_offsets"]
                fh.seek(base + start)
                arr = np.frombuffer(fh.read(end - start), dtype=DTYPES[info["dtype"]]).reshape(info["shape"])
                target[name].copy_(torch.from_numpy(arr.copy()))
    return module


def to_img(t):
    t = ((t.float().cpu().clamp(-1, 1) + 1) * 127.5).round().clamp(0, 255).byte()
    return t.permute(0, 2, 3, 1).numpy()


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--root", default=r"D:/AI/models/sv3d/diffusers")
    ap.add_argument("--image", required=True)
    ap.add_argument("--out", default=r"D:/AI/tmp/sv3d_ablate")
    ap.add_argument("--size", type=int, default=128)
    ap.add_argument("--steps", type=int, default=4)
    ap.add_argument("--frames", type=int, default=21)
    ap.add_argument("--seed", type=int, default=42)
    args = ap.parse_args()

    root = Path(args.root)
    out = Path(args.out)
    out.mkdir(parents=True, exist_ok=True)
    device, dtype = "cuda", torch.float16

    unet = load_strict(UNetSpatioTemporalConditionModel(**conv.unet_rules.CONFIG).half(), root / "unet" / "diffusion_pytorch_model.safetensors").to(device, dtype).eval()
    vae = load_strict(AutoencoderKL(**conv.VAE_CONFIG).half(), root / "vae" / "diffusion_pytorch_model.safetensors").to(device, dtype).eval()
    clip = load_strict(CLIPVisionModelWithProjection(conv.CLIP_CONFIG).half(), root / "image_encoder" / "model.safetensors").to(device, dtype).eval()

    cfg = json.loads((root / "scheduler" / "scheduler_config.json").read_text(encoding="utf-8"))
    scheduler = EulerDiscreteScheduler.from_config(cfg)
    scheduler.set_timesteps(args.steps, device=device)

    image = Image.open(args.image).convert("RGB").resize((args.size, args.size), Image.LANCZOS)
    fe = CLIPImageProcessor.from_pretrained(str(root / "image_encoder"))
    with torch.no_grad():
        embeds = clip(**fe(images=image, return_tensors="pt").to(device, dtype)).image_embeds.unsqueeze(1)
        px = torch.from_numpy(np.asarray(image, np.float32) / 127.5 - 1.0).permute(2, 0, 1)[None].to(device, dtype)
        img_lat = vae.encode(px).latent_dist.mode() * vae.config.scaling_factor

    F = args.frames
    h, w = img_lat.shape[-2:]
    g = torch.Generator(device=device).manual_seed(args.seed)
    noise = torch.randn(1, F, 4, h, w, generator=g, device=device, dtype=dtype)
    cond_aug = torch.full((1, 1), 0.02, device=device, dtype=dtype)
    img_lat_aug = img_lat + 0.02 * noise[:, :1]

    variants = {
        "A_real": (img_lat_aug, embeds),
        "B_zero_latent": (torch.zeros_like(img_lat_aug), embeds),
        "C_zero_clip": (img_lat_aug, torch.zeros_like(embeds)),
    }
    results = {}
    for name, (lat_cond, emb) in variants.items():
        scheduler.set_timesteps(args.steps, device=device)  # reset the scheduler's internal step index
        latents = noise * scheduler.init_noise_sigma
        for t in scheduler.timesteps:
            inp = torch.cat([scheduler.scale_model_input(latents, t),
                             lat_cond.repeat_interleave(F, dim=1)], dim=2)
            with torch.no_grad():
                eps = unet(inp, t, encoder_hidden_states=emb, added_time_ids=cond_aug, return_dict=False)[0]
            latents = scheduler.step(eps, t, latents).prev_sample
        with torch.no_grad():
            dec = vae.decode(latents[:, 0] / vae.config.scaling_factor, return_dict=False)[0]
        arr = to_img(dec)[0]
        Image.fromarray(arr).save(out / f"{name}.png")
        results[name] = arr
        print(f"{name}: saved, mean={arr.mean():.1f}", flush=True)
        del latents, dec

    def mse(a, b):
        return float(np.mean((results[a].astype(np.float64) - results[b].astype(np.float64)) ** 2))

    print("\npairwise MSE (0 = conditioning has no effect):")
    for a, b in (("A_real", "B_zero_latent"), ("A_real", "C_zero_clip"), ("B_zero_latent", "C_zero_clip")):
        print(f"  {a} vs {b}: {mse(a, b):.1f}")
    print("\nABLATION DONE")


if __name__ == "__main__":
    main()
