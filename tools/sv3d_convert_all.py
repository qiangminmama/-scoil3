"""Convert the full SV3D-u checkpoint (sv3d_u.safetensors, LDM/SGM format) to diffusers.

Parts:
  unet    model.diffusion_model.*                  -> UNetSpatioTemporalConditionModel
          (key rules in sv3d_u_convert.py)
  vae     first_stage_model.decoder.*              -> AutoencoderKL (decoder)
          conditioner.embedders.1.encoder.*        -> AutoencoderKL (encoder, quant_conv, post_quant_conv)
  clip    conditioner.embedders.0.open_clip.*      -> CLIPVisionModelWithProjection (ViT-H)

The same conversion functions are used for the alignment check and for writing.
The check runs on tensors of the right shape on the meta device, so it needs
only the safetensors header.

  python tools/sv3d_convert_all.py --ckpt D:/AI/models/sv3d/sv3d_u.safetensors
  python tools/sv3d_convert_all.py --ckpt ... --write D:/AI/models/sv3d/diffusers
"""
import argparse
import importlib.util
import json
import struct
from pathlib import Path

import torch
from diffusers import AutoencoderKL, UNetSpatioTemporalConditionModel
from diffusers.loaders.single_file_utils import convert_ldm_vae_checkpoint
from transformers import CLIPVisionConfig, CLIPVisionModelWithProjection

HERE = Path(__file__).resolve().parent
_spec = importlib.util.spec_from_file_location("sv3d_u_convert", HERE / "sv3d_u_convert.py")
unet_rules = importlib.util.module_from_spec(_spec)
_spec.loader.exec_module(unet_rules)

VAE_CONFIG = dict(
    in_channels=3, out_channels=3, latent_channels=4, layers_per_block=2,
    block_out_channels=[128, 256, 512, 512], norm_num_groups=32, sample_size=256,
    down_block_types=["DownEncoderBlock2D"] * 4, up_block_types=["UpDecoderBlock2D"] * 4,
    scaling_factor=0.18215,
)

CLIP_CONFIG = CLIPVisionConfig(
    hidden_size=1280, intermediate_size=5120, num_hidden_layers=32, num_attention_heads=16,
    image_size=224, patch_size=14, projection_dim=1024, hidden_act="gelu",
)

OPEN_CLIP = "conditioner.embedders.0.open_clip.model.visual."
VAE_ENC = "conditioner.embedders.1.encoder."


def read_header(path):
    with open(path, "rb") as fh:
        n = struct.unpack("<Q", fh.read(8))[0]
        header = json.loads(fh.read(n).decode("utf-8"))
    header.pop("__metadata__", None)
    return {k: tuple(v["shape"]) for k, v in header.items()}


def unet_map(shapes):
    """diffusers unet key -> source LDM key."""
    out = {}
    for k in shapes:
        if not k.startswith("model.diffusion_model."):
            continue
        local = k[len("model.diffusion_model."):]
        t = unet_rules.map_ldm_key(k) or unet_rules.map_block_key(local)
        if t is not None:
            out[t] = k
    return out


def vae_ldm_keys(get):
    """LDM-style VAE state dict (names the diffusers converter expects) from the source getter."""
    out = {}
    for k in get.keys():
        if k.startswith("first_stage_model.decoder."):
            out["decoder." + k[len("first_stage_model.decoder."):]] = k
        elif k.startswith(VAE_ENC + "encoder."):
            out["encoder." + k[len(VAE_ENC + "encoder."):]] = k
        elif k.startswith(VAE_ENC + "quant_conv."):
            out["quant_conv." + k[len(VAE_ENC + "quant_conv."):]] = k
        elif k.startswith(VAE_ENC + "post_quant_conv."):
            out["post_quant_conv." + k[len(VAE_ENC + "post_quant_conv."):]] = k
    return out


def clip_convert(get):
    """open_clip ViT -> CLIPVisionModelWithProjection state dict. get(name) returns a tensor."""
    g = lambda k: get(OPEN_CLIP + k)
    d = CLIP_CONFIG.hidden_size
    out = {
        "vision_model.embeddings.patch_embedding.weight": g("conv1.weight"),
        "vision_model.embeddings.class_embedding": g("class_embedding"),
        "vision_model.embeddings.position_embedding.weight": g("positional_embedding"),
        "vision_model.pre_layrnorm.weight": g("ln_pre.weight"),
        "vision_model.pre_layrnorm.bias": g("ln_pre.bias"),
        "vision_model.post_layernorm.weight": g("ln_post.weight"),
        "vision_model.post_layernorm.bias": g("ln_post.bias"),
        "visual_projection.weight": g("proj").t().contiguous(),
    }
    for i in range(CLIP_CONFIG.num_hidden_layers):
        b = f"transformer.resblocks.{i}."
        t = f"vision_model.encoder.layers.{i}."
        w, bias = g(b + "attn.in_proj_weight"), g(b + "attn.in_proj_bias")
        for j, name in enumerate(["q_proj", "k_proj", "v_proj"]):
            out[f"{t}self_attn.{name}.weight"] = w[j * d:(j + 1) * d].contiguous()
            out[f"{t}self_attn.{name}.bias"] = bias[j * d:(j + 1) * d].contiguous()
        out[f"{t}self_attn.out_proj.weight"] = g(b + "attn.out_proj.weight")
        out[f"{t}self_attn.out_proj.bias"] = g(b + "attn.out_proj.bias")
        out[f"{t}layer_norm1.weight"] = g(b + "ln_1.weight")
        out[f"{t}layer_norm1.bias"] = g(b + "ln_1.bias")
        out[f"{t}layer_norm2.weight"] = g(b + "ln_2.weight")
        out[f"{t}layer_norm2.bias"] = g(b + "ln_2.bias")
        out[f"{t}mlp.fc1.weight"] = g(b + "mlp.c_fc.weight")
        out[f"{t}mlp.fc1.bias"] = g(b + "mlp.c_fc.bias")
        out[f"{t}mlp.fc2.weight"] = g(b + "mlp.c_proj.weight")
        out[f"{t}mlp.fc2.bias"] = g(b + "mlp.c_proj.bias")
    return out


class ShapeGetter:
    """Header-only stand-in for safe_open: returns meta tensors of the right shape."""

    def __init__(self, shapes):
        self.shapes = shapes

    def keys(self):
        return self.shapes.keys()

    def __call__(self, name):
        return torch.empty(self.shapes[name], device="meta")


def compare(name, produced, expected):
    """produced/expected: key -> shape tuple."""
    missing = [k for k in expected if k not in produced]
    extra = [k for k in produced if k not in expected]
    bad = [(k, produced[k], expected[k]) for k in produced if k in expected and produced[k] != expected[k]]
    print(f"[{name}] produced: {len(produced)}  expected: {len(expected)}  "
          f"missing: {len(missing)}  extra: {len(extra)}  shape mismatches: {len(bad)}")
    for title, items in [("missing", missing), ("extra", extra), ("shape", bad)]:
        for it in items[:6]:
            print(f"   {title}: {it}")
    return not missing and not extra and not bad


def shapes_of(sd):
    return {k: tuple(v.shape) for k, v in sd.items()}


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--ckpt", required=True)
    ap.add_argument("--write", default="", help="folder for unet/, vae/, image_encoder/ safetensors")
    ap.add_argument("--parts", default="unet,vae,clip",
                    help="which parts to write; one at a time keeps peak memory low")
    ap.add_argument("--fp16", action="store_true",
                    help="store weights as float16 (halves the UNet from 6.1 GB to ~3 GB; "
                         "the 3080 runs fp16 anyway)")
    args = ap.parse_args()
    cast = (lambda t: t.to(torch.float16)) if args.fp16 else (lambda t: t)

    shapes = read_header(args.ckpt)
    src = ShapeGetter(shapes)
    ok = True

    # unet
    umap = unet_map(shapes)
    expected_unet = shapes_of(UNetSpatioTemporalConditionModel(**unet_rules.CONFIG).to("meta").state_dict())
    ok &= compare("unet", {t: shapes[s] for t, s in umap.items()}, expected_unet)

    # vae
    lmap = vae_ldm_keys(src)
    vae_in = {dst: src(s) for dst, s in lmap.items()}
    vae_out = convert_ldm_vae_checkpoint(vae_in, VAE_CONFIG)
    expected_vae = shapes_of(AutoencoderKL(**VAE_CONFIG).to("meta").state_dict())
    ok &= compare("vae", {k: tuple(v.shape) for k, v in vae_out.items()}, expected_vae)

    # clip
    clip_out = clip_convert(src)
    expected_clip = shapes_of(CLIPVisionModelWithProjection(CLIP_CONFIG).to("meta").state_dict())
    ok &= compare("clip", {k: tuple(v.shape) for k, v in clip_out.items()}, expected_clip)

    print("ALIGNMENT OK" if ok else "ALIGNMENT FAILED")

    if args.write:
        from safetensors import safe_open
        from safetensors.torch import save_file
        root = Path(args.write)
        for sub in ("unet", "vae", "image_encoder"):
            (root / sub).mkdir(parents=True, exist_ok=True)
        parts = set(args.parts.split(","))
        with safe_open(args.ckpt, framework="pt", device="cpu") as f:
            if "unet" in parts:
                save_file({t: cast(f.get_tensor(s)) for t, s in umap.items()},
                          root / "unet" / "diffusion_pytorch_model.safetensors")
                print("wrote unet", flush=True)
            if "vae" in parts:
                real_vae_in = {dst: f.get_tensor(s) for dst, s in lmap.items()}
                vae_sd = convert_ldm_vae_checkpoint(real_vae_in, VAE_CONFIG)
                save_file({k: cast(v) for k, v in vae_sd.items()},
                          root / "vae" / "diffusion_pytorch_model.safetensors")
                print("wrote vae", flush=True)
            if "clip" in parts:
                clip_sd = clip_convert(lambda name: f.get_tensor(name))
                save_file({k: cast(v) for k, v in clip_sd.items()},
                          root / "image_encoder" / "model.safetensors")
                print("wrote image_encoder", flush=True)
        print(f"done: {sorted(parts)} under {root}")


if __name__ == "__main__":
    main()
