"""One-step denoise probe for SV3D-u: isolates the UNet + conditioning from the sampler.

At a small noise level sigma the clean latent is almost given, so a correct denoiser must
recover the input view. One EDM v-prediction step:

    x_in  = c_in * (z + sigma * n)          c_in  = 1 / sqrt(sigma^2 + 1)
    v     = UNet(x_in, c_noise, cond)       c_noise = 0.25 * ln(sigma)
    x0    = c_skip * (z + sigma * n) + c_out * v

Frame 0 of x0 is decoded and compared with the input image (PSNR). The latent space is
the scaled one (decoding divides by scaling_factor). The image conditioning is the raw
(unscaled) encoder output, following diffusers' StableVideoDiffusionPipeline.
"""
import argparse
import importlib.util
import json
import math
import struct
from pathlib import Path

import numpy as np
import torch
from diffusers import AutoencoderKL, UNetSpatioTemporalConditionModel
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


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--root", default=r"D:/AI/models/sv3d/diffusers")
    ap.add_argument("--vae-dir", default=r"D:/AI/models/vae-sd21/vae")
    ap.add_argument("--image", default=r"D:/AI/tmp/hero.png")
    ap.add_argument("--size", type=int, default=256)
    ap.add_argument("--frames", type=int, default=21)
    ap.add_argument("--sigmas", default="0.05,0.3,1.0,3.0")
    ap.add_argument("--out", default=r"D:/AI/tmp/sv3d_probe")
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

    image = Image.open(args.image).convert("RGB").resize((args.size, args.size), Image.LANCZOS)
    ref = np.asarray(image)
    fe = CLIPImageProcessor.from_pretrained(str(root / "image_encoder"))
    with torch.no_grad():
        embeds = clip(**fe(images=image, return_tensors="pt").to(device, dtype)).image_embeds.unsqueeze(1)
        px = torch.from_numpy(ref.astype(np.float32) / 127.5 - 1.0).permute(2, 0, 1)[None].to(device, dtype)
        z_raw = vae.encode(px).latent_dist.mode()          # unscaled: the image conditioning
    z_clean = (z_raw * sf).unsqueeze(1).repeat(1, args.frames, 1, 1, 1)  # scaled: the target space
    cond = z_raw.unsqueeze(1).repeat(1, args.frames, 1, 1, 1).to(dtype)
    cond_aug = torch.full((1, 1), 0.02, device=device, dtype=dtype)

    g = torch.Generator(device=device).manual_seed(0)
    noise = torch.randn(z_clean.shape, generator=g, device=device, dtype=torch.float32)

    print(f"latent target std {float(z_clean.float().std()):.3f}  cond std {float(cond.float().std()):.3f}")
    for sigma in [float(s) for s in args.sigmas.split(",")]:
        x_noisy = z_clean.float() + sigma * noise
        c_in = 1.0 / math.sqrt(sigma ** 2 + 1.0)
        c_skip = 1.0 / (sigma ** 2 + 1.0)
        c_out = -sigma / math.sqrt(sigma ** 2 + 1.0)
        c_noise = 0.25 * math.log(sigma)
        with torch.no_grad():
            model_in = torch.cat([c_in * x_noisy, cond.float()], dim=2).to(dtype)  # 4 noisy + 4 cond = 8
            v = unet(model_in, torch.tensor([c_noise], device=device),
                     encoder_hidden_states=embeds, added_time_ids=cond_aug, return_dict=False)[0]
            x0 = c_skip * x_noisy + c_out * v.float()
            x0 = x0.to(dtype)
            # frame 0 is the input view: decode it and compare with the input image
            dec = vae.decode(x0[:, 0] / sf, return_dict=False)[0]
        arr = ((dec.float().cpu().clamp(-1, 1) + 1) * 127.5).round().clamp(0, 255).byte().permute(0, 2, 3, 1).numpy()[0]
        score = psnr(arr, ref)
        Image.fromarray(arr).save(out / f"x0_sigma_{sigma}.png")
        print(f"sigma {sigma:>5}: frame0 PSNR {score:6.2f} dB  |v| {float(v.float().abs().mean()):.3f}", flush=True)
    print("PROBE_DONE")


if __name__ == "__main__":
    main()
