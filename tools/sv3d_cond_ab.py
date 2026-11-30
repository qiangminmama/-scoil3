"""A/B the conditioning-latent convention for SV3D.

The official SVD code encodes the image without multiplying by vae.config.scaling_factor
but decodes after dividing by it. Either the latent space is scaled or it is not;
this test decides empirically which convention the converted UNet expects.

For cond_scale in {1.0, scaling_factor}: run 8 steps, decode, report PSNR vs input.
"""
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


def to_img(t):
    t = ((t.float().cpu().clamp(-1, 1) + 1) * 127.5).round().clamp(0, 255).byte()
    return t.permute(0, 2, 3, 1).numpy()[0]


def main():
    root = Path(r"D:/AI/models/sv3d/diffusers")
    vae_dir = r"D:/AI/models/vae-sd21/vae"
    img_path = r"D:/AI/tmp/hero.png"
    out = Path(r"D:/AI/tmp/sv3d_ab"); out.mkdir(parents=True, exist_ok=True)
    size, steps, frames, seed = 256, 8, 21, 42
    device, dtype = "cuda", torch.float16

    unet = load_strict(UNetSpatioTemporalConditionModel(**conv.unet_rules.CONFIG).half(),
                       root / "unet" / "diffusion_pytorch_model.safetensors").to(device, dtype).eval()
    vae = AutoencoderKL.from_pretrained(vae_dir, torch_dtype=dtype).to(device).eval()
    clip = load_strict(CLIPVisionModelWithProjection(conv.CLIP_CONFIG).half(),
                       root / "image_encoder" / "model.safetensors").to(device, dtype).eval()
    sf = float(vae.config.scaling_factor)
    scheduler = EulerDiscreteScheduler.from_config(
        json.loads((root / "scheduler" / "scheduler_config.json").read_text(encoding="utf-8")))

    image = Image.open(img_path).convert("RGB").resize((size, size), Image.LANCZOS)
    ref = np.asarray(image)
    fe = CLIPImageProcessor.from_pretrained(str(root / "image_encoder"))
    with torch.no_grad():
        embeds = clip(**fe(images=image, return_tensors="pt").to(device, dtype)).image_embeds.unsqueeze(1)
    px = torch.from_numpy(ref.astype(np.float32) / 127.5 - 1.0).permute(2, 0, 1)[None].to(device, dtype)

    g = torch.Generator(device=device).manual_seed(seed)
    noise_px = torch.randn(px.shape, generator=g, device=device, dtype=px.dtype)
    with torch.no_grad():
        z_raw = vae.encode(px + 0.02 * noise_px).latent_dist.mode()

    cond_aug = torch.full((1, 1), 0.02, device=device, dtype=dtype)
    results = {}
    for name, scale in (("cond_raw", 1.0), ("cond_scaled", sf)):
        scheduler.set_timesteps(steps, device=device)
        g = torch.Generator(device=device).manual_seed(seed)
        noise = torch.randn(1, frames, 4, z_raw.shape[-2], z_raw.shape[-1], generator=g, device=device, dtype=dtype)
        cond = (z_raw * scale).unsqueeze(1).repeat(1, frames, 1, 1, 1).to(dtype)
        latents = noise * scheduler.init_noise_sigma
        for t in scheduler.timesteps:
            mi = torch.cat([scheduler.scale_model_input(latents, t), cond], dim=2)
            with torch.no_grad():
                eps = unet(mi, t, encoder_hidden_states=embeds, added_time_ids=cond_aug, return_dict=False)[0]
            latents = scheduler.step(eps, t, latents).prev_sample
        with torch.no_grad():
            dec = vae.decode(latents[:, 0] / sf, return_dict=False)[0]
        arr = to_img(dec)
        Image.fromarray(arr).save(out / f"{name}.png")
        score = psnr(arr, ref)
        results[name] = score
        print(f"{name} (scale={scale:.5f}): PSNR {score:.2f} dB", flush=True)
        del latents, dec

    best = max(results, key=results.get)
    print(f"\nbest convention: {best} ({results[best]:.2f} dB)")
    print("AB_DONE")


if __name__ == "__main__":
    main()
