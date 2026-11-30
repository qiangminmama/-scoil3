"""Minimal SV3D-u sampler: verify the conditioning path before generating 21 frames.

  python tools/sv3d_sample_min.py --root D:/AI/models/sv3d/diffusers \
      --image D:/AI/tmp/hero.png --out D:/AI/tmp/sv3d_min --size 256 --steps 8

What it checks, in order:
  1. unet / vae / image_encoder load key-by-key (no mmap, Windows page file is small)
  2. the conditioning path: CLIP image embedding + image latent concatenation + cond_aug
  3. frame 0 of the orbit should reproduce the input view -> PSNR is the acceptance test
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
from transformers import CLIPImageProcessor, CLIPVisionConfig, CLIPVisionModelWithProjection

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
        missing = [k for k in target if k not in header]
        unexpected = [k for k in header if k not in target]
        if missing or unexpected:
            raise RuntimeError(f"key mismatch: missing={missing[:5]} unexpected={unexpected[:5]}")
        with torch.no_grad():
            for name, info in header.items():
                start, end = info["data_offsets"]
                fh.seek(base + start)
                raw = fh.read(end - start)
                arr = np.frombuffer(raw, dtype=DTYPES[info["dtype"]]).reshape(info["shape"])
                t = torch.from_numpy(arr.copy())
                if tuple(t.shape) != tuple(target[name].shape):
                    raise RuntimeError(f"shape mismatch {name}")
                target[name].copy_(t.to(target[name].dtype))
                del raw, arr, t
    return module


def psnr(a: np.ndarray, b: np.ndarray) -> float:
    mse = float(np.mean((a.astype(np.float64) - b.astype(np.float64)) ** 2))
    return 99.0 if mse <= 1e-9 else float(10 * np.log10(255.0 ** 2 / mse))


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--root", default=r"D:/AI/models/sv3d/diffusers")
    ap.add_argument("--image", required=True)
    ap.add_argument("--out", default=r"D:/AI/tmp/sv3d_min")
    ap.add_argument("--size", type=int, default=256)
    ap.add_argument("--steps", type=int, default=8)
    ap.add_argument("--frames", type=int, default=21)
    ap.add_argument("--seed", type=int, default=42)
    ap.add_argument("--cond-aug", type=float, default=0.02)
    ap.add_argument("--decode-frames", type=int, default=1, help="how many frames to VAE-decode")
    ap.add_argument("--vae-dir", default=r"D:/AI/models/vae-sd21/vae",
                    help="standard diffusers VAE; the hand-converted one round-trips at 10 dB and is unusable")
    args = ap.parse_args()

    root = Path(args.root)
    out = Path(args.out)
    out.mkdir(parents=True, exist_ok=True)
    device = "cuda" if torch.cuda.is_available() else "cpu"
    dtype = torch.float16 if device == "cuda" else torch.float32

    unet = load_strict(UNetSpatioTemporalConditionModel(**conv.unet_rules.CONFIG).half(),
                       root / "unet" / "diffusion_pytorch_model.safetensors").to(device, dtype).eval()
    print(f"unet loaded  vram {torch.cuda.memory_allocated()/1e9:.2f} GB", flush=True)

    vae = AutoencoderKL.from_pretrained(args.vae_dir, torch_dtype=dtype).to(device).eval()
    print(f"vae loaded   vram {torch.cuda.memory_allocated()/1e9:.2f} GB  "
          f"(from {args.vae_dir})", flush=True)

    clip = load_strict(CLIPVisionModelWithProjection(conv.CLIP_CONFIG).half(),
                       root / "image_encoder" / "model.safetensors").to(device, dtype).eval()
    print(f"clip loaded  vram {torch.cuda.memory_allocated()/1e9:.2f} GB", flush=True)

    cfg = json.load(open(DEST_CFG := (root / "scheduler" / "scheduler_config.json"), encoding="utf-8")) \
        if (root / "scheduler" / "scheduler_config.json").exists() else \
        json.load(open(Path(__file__).resolve().parents[1] / ".." / "models" / "sv3d" / "cfg"
                       / "scheduler_scheduler_config.json", encoding="utf-8"))
    scheduler = EulerDiscreteScheduler.from_config(cfg)
    scheduler.set_timesteps(args.steps, device=device)
    print("sigma schedule:", [round(float(s), 2) for s in scheduler.sigmas[:6]], "...", flush=True)

    # ---- conditioning image ----
    image = Image.open(args.image).convert("RGB").resize((args.size, args.size), Image.LANCZOS)
    image.save(out / "input.png")

    fe = CLIPImageProcessor.from_pretrained(str(root / "image_encoder"))
    clip_inputs = fe(images=image, return_tensors="pt").to(device, dtype)
    with torch.no_grad():
        image_embeds = clip(**clip_inputs).image_embeds          # (1, 1024)
    image_embeds = image_embeds.unsqueeze(1)                      # (1, 1, 1024)

    px = torch.from_numpy(np.asarray(image, np.float32) / 127.5 - 1.0)
    px = px.permute(2, 0, 1).unsqueeze(0).to(device, dtype)
    with torch.no_grad():
        image_latent = vae.encode(px).latent_dist.mode() * vae.config.scaling_factor  # (1,4,h,w)
    print("image latent:", tuple(image_latent.shape), flush=True)

    # ---- sampling: mirror diffusers' StableVideoDiffusionPipeline ----
    #  * noise augmentation happens in *pixel* space, before the VAE encode
    #  * the encoded image latent is NOT multiplied by vae.config.scaling_factor
    #    (that factor is only applied on decode in this diffusers version)
    #  * image latent is repeated to (B, F, C, h, w) and concatenated on dim=2
    F = args.frames
    g = torch.Generator(device=device).manual_seed(args.seed)
    noise_px = torch.randn(px.shape, generator=g, device=device, dtype=px.dtype)
    px_aug = px + args.cond_aug * noise_px
    with torch.no_grad():
        image_latent_raw = vae.encode(px_aug).latent_dist.mode()
    image_latents = image_latent_raw.unsqueeze(1).repeat(1, F, 1, 1, 1).to(dtype)
    print("image latent (raw):", tuple(image_latent_raw.shape), flush=True)

    noise = torch.randn(1, F, 4, image_latent_raw.shape[-2], image_latent_raw.shape[-1],
                        generator=g, device=device, dtype=dtype)
    cond_aug = torch.full((1, 1), args.cond_aug, device=device, dtype=dtype)
    latents = noise * scheduler.init_noise_sigma

    for i, t in enumerate(scheduler.timesteps):
        model_input = scheduler.scale_model_input(latents, t)
        model_input = torch.cat([model_input, image_latents], dim=2)
        with torch.no_grad():
            eps = unet(model_input, t, encoder_hidden_states=image_embeds,
                       added_time_ids=cond_aug, return_dict=False)[0]
        latents = scheduler.step(eps, t, latents).prev_sample
        if i % 4 == 0 or i == len(scheduler.timesteps) - 1:
            print(f"  step {i+1}/{len(scheduler.timesteps)} t={float(t):.2f} "
                  f"vram {torch.cuda.max_memory_allocated()/1e9:.2f} GB", flush=True)

    # ---- decode ----
    # The converted VAE is a 2D AutoencoderKL (no temporal decoder), so frames are
    # decoded one at a time; num_frames is not a valid argument here.
    n = min(args.decode_frames, F)
    frames = []
    for i in range(n):
        with torch.no_grad():
            dec = vae.decode(latents[:, i] / vae.config.scaling_factor, return_dict=False)[0]
        frames.append(dec)
    dec = torch.cat(frames, dim=0)
    dec = ((dec.float().cpu().clamp(-1, 1) + 1) * 127.5).round().clamp(0, 255).byte().permute(0, 2, 3, 1).numpy()

    for i in range(n):
        Image.fromarray(dec[i]).save(out / f"frame_{i:02d}.png")

    ref = np.asarray(image)
    score = psnr(dec[0], ref)
    print(f"\nframe0 vs input PSNR = {score:.2f} dB")
    print(f"decoded {n} frame(s) -> {out}")
    print("PASS" if score >= 18 else "FAIL (conditioning path is wrong)")

    (out / "metrics.json").write_text(json.dumps({
        "size": args.size, "steps": args.steps, "frames": F,
        "psnr_frame0": round(score, 2),
        "vramPeakGB": round(torch.cuda.max_memory_allocated() / 1e9, 2),
        "scheduler": "EulerDiscreteScheduler", "condAug": args.cond_aug,
    }, ensure_ascii=False, indent=2), encoding="utf-8")


if __name__ == "__main__":
    main()
