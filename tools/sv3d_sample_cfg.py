"""SV3D-u sampler with the official triangle classifier-free guidance (21 frames).

Matches the sampler the model was trained for:
  * conditional branch: image latent (raw) + CLIP embedding + cond_aug
  * unconditional branch: image latent zeroed + CLIP embedding zeroed
  * guidance per frame: triangle schedule from min_scale (1.0) up to max_scale (2.5) and back
  * eps = uncond + g * (cond - uncond)

Acceptance: frame 0 PSNR against the input view, plus the 21 decoded frames saved to disk.
The VAE is the standard SD2.1 VAE (the hand-converted decoder is wrong, see sv3d_vae_compare).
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
                start, end = info["data_offsets"]
                fh.seek(base + start)
                arr = np.frombuffer(fh.read(end - start), dtype=DTYPES[info["dtype"]]).reshape(info["shape"])
                target[name].copy_(torch.from_numpy(arr.copy()))
    return module


def psnr(a, b):
    mse = float(np.mean((a.astype(np.float64) - b.astype(np.float64)) ** 2))
    return 99.0 if mse <= 1e-9 else float(10 * np.log10(255.0 ** 2 / mse))


def triangle_guidance(frames, lo, hi):
    """Per-frame scale: rises lo->hi over the first half, falls hi->lo over the second half."""
    up = torch.linspace(lo, hi, frames // 2 + 1)[1:]
    down = torch.linspace(hi, lo, frames - frames // 2 + 1)[1:]
    return torch.cat([up, down])


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--root", default=r"D:/AI/models/sv3d/diffusers")
    ap.add_argument("--vae-dir", default=r"D:/AI/models/vae-sd21/vae")
    ap.add_argument("--image", default=r"D:/AI/tmp/hero.png")
    ap.add_argument("--out", default=r"D:/AI/tmp/sv3d_cfg")
    ap.add_argument("--size", type=int, default=256)
    ap.add_argument("--steps", type=int, default=25)
    ap.add_argument("--frames", type=int, default=21)
    ap.add_argument("--min-guidance", type=float, default=1.0)
    ap.add_argument("--max-guidance", type=float, default=2.5)
    ap.add_argument("--cond-aug", type=float, default=0.02)
    ap.add_argument("--seed", type=int, default=42)
    args = ap.parse_args()

    root = Path(args.root)
    out = Path(args.out)
    out.mkdir(parents=True, exist_ok=True)
    device, dtype = "cuda", torch.float16

    unet = load_strict(UNetSpatioTemporalConditionModel(**conv.unet_rules.CONFIG).half(),
                       root / "unet" / "diffusion_pytorch_model.safetensors").to(device, dtype).eval()
    clip = load_strict(CLIPVisionModelWithProjection(conv.CLIP_CONFIG).half(),
                       root / "image_encoder" / "model.safetensors").to(device, dtype).eval()
    vae = AutoencoderKL.from_pretrained(args.vae_dir, torch_dtype=dtype).to(device).eval()
    sf = float(vae.config.scaling_factor)
    scheduler = EulerDiscreteScheduler.from_config(
        json.loads((Path(r"D:/AI/models/sv3d/cfg") / "scheduler_scheduler_config.json").read_text(encoding="utf-8")))

    image = Image.open(args.image).convert("RGB").resize((args.size, args.size), Image.LANCZOS)
    ref = np.asarray(image)
    fe = CLIPImageProcessor.from_pretrained(str(root / "image_encoder"))
    with torch.no_grad():
        embeds = clip(**fe(images=image, return_tensors="pt").to(device, dtype)).image_embeds.unsqueeze(1)
        px = torch.from_numpy(ref.astype(np.float32) / 127.5 - 1.0).permute(2, 0, 1)[None].to(device, dtype)
        g = torch.Generator(device=device).manual_seed(args.seed)
        px_aug = px + args.cond_aug * torch.randn(px.shape, generator=g, device=device, dtype=px.dtype)
        z_raw = vae.encode(px_aug).latent_dist.mode()          # raw: conditioning, as in the pipeline

    F = args.frames
    cond_lat = z_raw.unsqueeze(1).repeat(1, F, 1, 1, 1).to(dtype)
    zero_lat = torch.zeros_like(cond_lat)
    emb_uncond = torch.zeros_like(embeds)
    added = torch.full((1, 1), args.cond_aug, device=device, dtype=dtype)
    added_uncond = torch.zeros_like(added)  # official guider zeroes vector, crossattn and concat

    scheduler.set_timesteps(args.steps, device=device)
    gen = torch.Generator(device=device).manual_seed(args.seed)
    latents = torch.randn(1, F, 4, z_raw.shape[-2], z_raw.shape[-1], generator=gen,
                          device=device, dtype=torch.float32) * scheduler.init_noise_sigma
    guide = triangle_guidance(F, args.min_guidance, args.max_guidance).to(device, torch.float32)
    guide = guide.view(1, F, 1, 1, 1)

    for i, t in enumerate(scheduler.timesteps):
        x_in = scheduler.scale_model_input(latents, t).to(dtype)
        with torch.no_grad():
            eps_c = unet(torch.cat([x_in, cond_lat], dim=2), t, encoder_hidden_states=embeds,
                         added_time_ids=added, return_dict=False)[0].float()
            eps_u = unet(torch.cat([x_in, zero_lat], dim=2), t, encoder_hidden_states=emb_uncond,
                         added_time_ids=added_uncond, return_dict=False)[0].float()
        eps = eps_u + guide * (eps_c - eps_u)
        latents = scheduler.step(eps, t, latents).prev_sample
        if i % 5 == 0 or i == len(scheduler.timesteps) - 1:
            print(f"step {i + 1}/{len(scheduler.timesteps)}", flush=True)

    frames = []
    with torch.no_grad():
        for f_i in range(F):
            dec = vae.decode((latents[:, f_i] / sf).to(dtype), return_dict=False)[0]
            arr = ((dec.float().cpu().clamp(-1, 1) + 1) * 127.5).round().clamp(0, 255).byte().permute(0, 2, 3, 1).numpy()[0]
            Image.fromarray(arr).save(out / f"frame_{f_i:02d}.png")
            frames.append(arr)

    score0 = psnr(frames[0], ref)
    print(f"frame0 vs input PSNR = {score0:.2f} dB  ({F} frames -> {out})", flush=True)
    (out / "metrics.json").write_text(json.dumps({
        "steps": args.steps, "frames": F, "guidance": [args.min_guidance, args.max_guidance],
        "condAug": args.cond_aug, "psnr_frame0": round(score0, 2),
        "vae": "standard SD2.1 (decoder conv_in of converted weights is wrong)",
    }, indent=2), encoding="utf-8")
    print("SAMPLE_DONE", flush=True)


if __name__ == "__main__":
    main()
