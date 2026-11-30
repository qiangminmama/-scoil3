"""VAE round-trip check: encode an image and decode it back.

If PSNR here is low, the VAE conversion is broken and every downstream number is
meaningless. A healthy SD/SVD VAE round-trips at roughly 30+ dB.
"""
import importlib.util
import json
import struct
from pathlib import Path

import numpy as np
import torch
from diffusers import AutoencoderKL
from PIL import Image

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
    root = Path(r"D:/AI/models/sv3d/diffusers")
    img_path = r"D:/AI/tmp/hero.png"
    out = Path(r"D:/AI/tmp/sv3d_vae_rt")
    out.mkdir(parents=True, exist_ok=True)
    device, dtype = "cuda", torch.float16

    vae = load_strict(AutoencoderKL(**conv.VAE_CONFIG).half(),
                      root / "vae" / "diffusion_pytorch_model.safetensors").to(device, dtype).eval()
    print("vae config: scaling_factor =", vae.config.scaling_factor,
          "| latent_channels =", vae.config.latent_channels)

    for size in (256, 576):
        image = Image.open(img_path).convert("RGB").resize((size, size), Image.LANCZOS)
        px = torch.from_numpy(np.asarray(image, np.float32) / 127.5 - 1.0).permute(2, 0, 1)[None].to(device, dtype)
        with torch.no_grad():
            lat = vae.encode(px).latent_dist.mode() * vae.config.scaling_factor
            dec = vae.decode(lat / vae.config.scaling_factor, return_dict=False)[0]
        arr = ((dec.float().cpu().clamp(-1, 1) + 1) * 127.5).round().clamp(0, 255).byte().permute(0, 2, 3, 1).numpy()[0]
        ref = np.asarray(image)
        score = psnr(arr, ref)
        Image.fromarray(arr).save(out / f"roundtrip_{size}.png")
        side = Image.new("RGB", (size * 2, size), "white")
        side.paste(image, (0, 0))
        side.paste(Image.fromarray(arr), (size, 0))
        side.save(out / f"compare_{size}.png")
        print(f"size {size}: latent {tuple(lat.shape)} round-trip PSNR = {score:.2f} dB", flush=True)

    print("VAE_RT_DONE")


if __name__ == "__main__":
    main()
