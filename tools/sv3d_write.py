"""Write the converted SV3D-u parts as fp16 safetensors (unet, vae, image_encoder).

Each tensor is copied to fp16 as it is read, so no tensor keeps a reference into the
memory-mapped checkpoint. This is the path verified step by step on this machine.

  python tools/sv3d_write.py --ckpt D:/AI/models/sv3d/sv3d_u.safetensors --root D:/AI/models/sv3d/diffusers
"""
import argparse
import importlib.util
from pathlib import Path

import torch
from diffusers.loaders.single_file_utils import convert_ldm_vae_checkpoint
from safetensors import safe_open
from safetensors.torch import save_file

HERE = Path(__file__).resolve().parent


def load_module(name, path):
    spec = importlib.util.spec_from_file_location(name, path)
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    return mod


conv = load_module("sv3d_convert_all", HERE / "sv3d_convert_all.py")
rules = conv.unet_rules


def fp16(t):
    return t.to(torch.float16).clone().contiguous()


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--ckpt", required=True)
    ap.add_argument("--root", required=True)
    ap.add_argument("--parts", default="unet,vae,clip")
    args = ap.parse_args()
    root = Path(args.root)
    parts = set(args.parts.split(","))
    for sub in ("unet", "vae", "image_encoder"):
        (root / sub).mkdir(parents=True, exist_ok=True)

    with safe_open(args.ckpt, framework="pt", device="cpu") as f:
        keys = list(f.keys())

        if "unet" in parts:
            umap = {}
            for k in keys:
                if not k.startswith("model.diffusion_model."):
                    continue
                local = k[len("model.diffusion_model."):]
                t = rules.map_ldm_key(k) or rules.map_block_key(local)
                if t is not None:
                    umap[t] = k
            out = {t: fp16(f.get_tensor(src)) for t, src in umap.items()}
            save_file(out, str(root / "unet" / "diffusion_pytorch_model.safetensors"))
            print(f"unet: wrote {len(out)} tensors", flush=True)
            del out

        if "vae" in parts:
            ldm = {}
            for k in keys:
                if k.startswith("first_stage_model.decoder."):
                    ldm["decoder." + k[len("first_stage_model.decoder."):]] = fp16(f.get_tensor(k))
                elif k.startswith(conv.VAE_ENC + "encoder."):
                    ldm["encoder." + k[len(conv.VAE_ENC + "encoder."):]] = fp16(f.get_tensor(k))
                elif k.startswith(conv.VAE_ENC + "quant_conv."):
                    ldm["quant_conv." + k[len(conv.VAE_ENC + "quant_conv."):]] = fp16(f.get_tensor(k))
                elif k.startswith(conv.VAE_ENC + "post_quant_conv."):
                    ldm["post_quant_conv." + k[len(conv.VAE_ENC + "post_quant_conv."):]] = fp16(f.get_tensor(k))
            vae_sd = convert_ldm_vae_checkpoint(ldm, conv.VAE_CONFIG)
            save_file({k: v.to(torch.float16).contiguous() for k, v in vae_sd.items()},
                      str(root / "vae" / "diffusion_pytorch_model.safetensors"))
            print(f"vae: wrote {len(vae_sd)} tensors", flush=True)
            del ldm, vae_sd

        if "clip" in parts:
            clip_sd = conv.clip_convert(lambda name: fp16(f.get_tensor(name)))
            save_file({k: v.contiguous() for k, v in clip_sd.items()},
                      str(root / "image_encoder" / "model.safetensors"))
            print(f"image_encoder: wrote {len(clip_sd)} tensors", flush=True)

    print("done", flush=True)


if __name__ == "__main__":
    main()
