"""Strict-load the converted SV3D-u weights into diffusers and run one UNet forward.

  python tools/sv3d_verify_load.py --root D:/AI/models/sv3d/diffusers

Checks:
  * unet / vae / image_encoder load with strict=True (no missing, no unexpected keys)
  * one UNet forward on a 21-frame latent batch gives the expected shape and finite values
"""
import argparse
import importlib.util
import json
import struct
from pathlib import Path

import numpy as np
import torch
from diffusers import AutoencoderKL, UNetSpatioTemporalConditionModel
from transformers import CLIPVisionConfig, CLIPVisionModelWithProjection

HERE = Path(__file__).resolve().parent
_spec = importlib.util.spec_from_file_location("sv3d_convert_all", HERE / "sv3d_convert_all.py")
conv = importlib.util.module_from_spec(_spec)
_spec.loader.exec_module(conv)

DTYPES = {"F16": np.float16, "F32": np.float32, "BF16": None}


def load_strict(module, path):
    """strict=True equivalent that reads one tensor at a time with plain file reads.
    Memory-mapping the 2.9 GB file fails here (Windows page file is too small, os error 1455)."""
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
                start, end = info["offset_bytes"] if "offset_bytes" in info else info["data_offsets"]
                fh.seek(base + start)
                raw = fh.read(end - start)
                arr = np.frombuffer(raw, dtype=DTYPES[info["dtype"]]).reshape(info["shape"])
                t = torch.from_numpy(arr.copy())
                if tuple(t.shape) != tuple(target[name].shape):
                    raise RuntimeError(f"shape mismatch {name}: {tuple(t.shape)} vs {tuple(target[name].shape)}")
                target[name].copy_(t.to(target[name].dtype))
                del raw, arr, t
    return module


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--root", required=True)
    ap.add_argument("--device", default="cuda" if torch.cuda.is_available() else "cpu")
    args = ap.parse_args()
    root = Path(args.root)

    unet = load_strict(UNetSpatioTemporalConditionModel(**conv.unet_rules.CONFIG).half(),
                       root / "unet" / "diffusion_pytorch_model.safetensors")
    print("unet: strict load OK", flush=True)

    vae = load_strict(AutoencoderKL(**conv.VAE_CONFIG).half(), root / "vae" / "diffusion_pytorch_model.safetensors")
    print("vae: strict load OK", flush=True)

    clip = load_strict(CLIPVisionModelWithProjection(conv.CLIP_CONFIG).half(),
                       root / "image_encoder" / "model.safetensors")
    print("image_encoder: strict load OK", flush=True)

    unet = unet.to(args.device, torch.float16 if args.device == "cuda" else torch.float32).eval()
    dtype = next(unet.parameters()).dtype
    frames = conv.unet_rules.CONFIG["num_frames"]
    latents = torch.randn(1, frames, 8, 72, 72, device=args.device, dtype=dtype)
    cond = torch.zeros(1, 1, 1024, device=args.device, dtype=dtype)
    cond_aug = torch.full((1, 1), 0.02, device=args.device, dtype=dtype)
    with torch.no_grad():
        out = unet(latents, torch.tensor([500.0], device=args.device),
                   encoder_hidden_states=cond, added_time_ids=cond_aug, return_dict=False)[0]
    print("unet forward:", tuple(out.shape), "finite:", bool(torch.isfinite(out).all()))
    print("VERIFY OK" if tuple(out.shape) == (1, frames, 4, 72, 72) and torch.isfinite(out).all() else "VERIFY FAILED")


if __name__ == "__main__":
    main()
