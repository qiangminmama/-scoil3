"""Alignment check for SV3D-u (sv3d_u.safetensors) -> diffusers SVD UNet.

sv3d_u has no camera conditioning: its label embedding takes only cond_aug
(256 dims), so it is the standard SVD spatio-temporal UNet with
projection_class_embeddings_input_dim=256. The official SV3D-p (camera-conditioned)
variant needs the custom UNet and is NOT what this file is.

This script:
  1. builds diffusers' UNetSpatioTemporalConditionModel on the meta device (no VRAM, no weights)
  2. maps every LDM key of model.diffusion_model.* to its diffusers name
  3. reports unmatched keys on both sides and shape mismatches

Run: python tools/sv3d_u_convert.py --ckpt D:/AI/models/sv3d/sv3d_u.safetensors
"""
import argparse
import json
import re
import struct
from collections import OrderedDict

import torch
from diffusers import UNetSpatioTemporalConditionModel

CONFIG = dict(
    sample_size=72,
    in_channels=8,
    out_channels=4,
    down_block_types=(
        "CrossAttnDownBlockSpatioTemporal",
        "CrossAttnDownBlockSpatioTemporal",
        "CrossAttnDownBlockSpatioTemporal",
        "DownBlockSpatioTemporal",
    ),
    up_block_types=(
        "UpBlockSpatioTemporal",
        "CrossAttnUpBlockSpatioTemporal",
        "CrossAttnUpBlockSpatioTemporal",
        "CrossAttnUpBlockSpatioTemporal",
    ),
    block_out_channels=(320, 640, 1280, 1280),
    addition_time_embed_dim=256,
    projection_class_embeddings_input_dim=256,  # sv3d_u: cond_aug only
    layers_per_block=2,
    cross_attention_dim=1024,
    transformer_layers_per_block=1,
    num_attention_heads=(5, 10, 20, 20),
    num_frames=21,
)


def read_safetensors_header(path):
    with open(path, "rb") as fh:
        n = struct.unpack("<Q", fh.read(8))[0]
        header = json.loads(fh.read(n).decode("utf-8"))
    header.pop("__metadata__", None)
    return {k: tuple(v["shape"]) for k, v in header.items()}


def expected_diffusers_shapes():
    with torch.device("meta"):
        model = UNetSpatioTemporalConditionModel(**CONFIG)
    return {k: tuple(v.shape) for k, v in model.state_dict().items()}


RES_MAP = {
    "in_layers.0": "spatial_res_block.norm1",
    "in_layers.2": "spatial_res_block.conv1",
    "emb_layers.1": "spatial_res_block.time_emb_proj",
    "out_layers.0": "spatial_res_block.norm2",
    "out_layers.3": "spatial_res_block.conv2",
    "skip_connection": "spatial_res_block.conv_shortcut",
}
TEMP_RES_MAP = {
    "time_stack.in_layers.0": "temporal_res_block.norm1",
    "time_stack.in_layers.2": "temporal_res_block.conv1",
    "time_stack.emb_layers.1": "temporal_res_block.time_emb_proj",
    "time_stack.out_layers.0": "temporal_res_block.norm2",
    "time_stack.out_layers.3": "temporal_res_block.conv2",
}


def map_ldm_key(key):
    """LDM model.diffusion_model.* key -> diffusers key, or None if unmapped."""
    k = key[len("model.diffusion_model."):] if key.startswith("model.diffusion_model.") else key

    m = re.match(r"^time_embed\.(\d)\.(weight|bias)$", k)
    if m:
        return f"time_embedding.linear_{1 if m.group(1) == '0' else 2}.{m.group(2)}"
    m = re.match(r"^label_emb\.0\.(\d)\.(weight|bias)$", k)
    if m:
        return f"add_embedding.linear_{1 if m.group(1) == '0' else 2}.{m.group(2)}"
    m = re.match(r"^input_blocks\.0\.0\.(weight|bias)$", k)
    if m:
        return f"conv_in.{m.group(1)}"
    m = re.match(r"^out\.0\.(weight|bias)$", k)
    if m:
        return f"conv_norm_out.{m.group(1)}"
    m = re.match(r"^out\.2\.(weight|bias)$", k)
    if m:
        return f"conv_out.{m.group(1)}"

    return None  # block-level keys handled by map_block_key


# SGM input_blocks index -> (diffusers down level, resnet/attn index); downsample blocks separately
INPUT_BLOCK = {1: (0, 0), 2: (0, 1), 4: (1, 0), 5: (1, 1), 7: (2, 0), 8: (2, 1), 10: (3, 0), 11: (3, 1)}
INPUT_DOWNSAMPLE = {3: 0, 6: 1, 9: 2}


def map_res(dprefix, rest):
    """rest: key remainder inside a VideoResBlock (spatial + temporal branches)."""
    if rest == "time_mixer.mix_factor":
        return f"{dprefix}.time_mixer.mix_factor"
    for ldm, dif in TEMP_RES_MAP.items():
        if rest.startswith(ldm + "."):
            return f"{dprefix}.{dif}.{rest[len(ldm) + 1:]}"
    for ldm, dif in RES_MAP.items():
        if rest.startswith(ldm + "."):
            return f"{dprefix}.{dif}.{rest[len(ldm) + 1:]}"
    return None


def map_attn(dprefix, rest):
    """rest: key remainder inside a SpatialTransformer / SVD TransformerSpatioTemporal block."""
    if rest == "time_mixer.mix_factor":
        return f"{dprefix}.time_mixer.mix_factor"
    m = re.match(r"^time_pos_embed\.(\d)\.(weight|bias)$", rest)
    if m:
        return f"{dprefix}.time_pos_embed.linear_{1 if m.group(1) == '0' else 2}.{m.group(2)}"
    m = re.match(r"^time_stack\.(\d+)\.(.*)$", rest)
    if m:
        return f"{dprefix}.temporal_transformer_blocks.{m.group(1)}.{m.group(2)}"
    m = re.match(r"^transformer_blocks\.(\d+)\.(.*)$", rest)
    if m:
        return f"{dprefix}.transformer_blocks.{m.group(1)}.{m.group(2)}"
    if rest.startswith(("norm.", "proj_in.", "proj_out.")):
        return f"{dprefix}.{rest}"
    return None


def map_block_key(k):
    m = re.match(r"^input_blocks\.(\d+)\.(.*)$", k)
    if m:
        idx, rest = int(m.group(1)), m.group(2)
        if idx in INPUT_DOWNSAMPLE:
            lvl = INPUT_DOWNSAMPLE[idx]
            return f"down_blocks.{lvl}.downsamplers.0.conv.{rest[len('0.op.'):]}" if rest.startswith("0.op.") else None
        lvl, j = INPUT_BLOCK[idx]
        if rest.startswith("0."):
            return map_res(f"down_blocks.{lvl}.resnets.{j}", rest[2:])
        if rest.startswith("1."):
            return map_attn(f"down_blocks.{lvl}.attentions.{j}", rest[2:])
        return None

    m = re.match(r"^middle_block\.(\d)\.(.*)$", k)
    if m:
        mid, rest = int(m.group(1)), m.group(2)
        if mid == 0:
            return map_res("mid_block.resnets.0", rest)
        if mid == 1:
            return map_attn("mid_block.attentions.0", rest)
        return map_res("mid_block.resnets.1", rest)

    m = re.match(r"^output_blocks\.(\d+)\.(.*)$", k)
    if m:
        b, rest = int(m.group(1)), m.group(2)
        up, j = b // 3, b % 3
        if rest.startswith("0."):
            return map_res(f"up_blocks.{up}.resnets.{j}", rest[2:])
        if up == 0:  # top level has no attention; its upsample sits in slot 1
            if rest.startswith("1.conv."):
                return f"up_blocks.0.upsamplers.0.conv.{rest[len('1.conv.'):]}"
            return None
        if rest.startswith("1."):
            return map_attn(f"up_blocks.{up}.attentions.{j}", rest[2:])
        if rest.startswith("2.conv."):
            return f"up_blocks.{up}.upsamplers.0.conv.{rest[len('2.conv.'):]}"
        return None
    return None


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--ckpt", required=True)
    ap.add_argument("--write", default="", help="optional: write the converted UNet safetensors here "
                                                "(needs the complete checkpoint file)")
    args = ap.parse_args()

    ldm = read_safetensors_header(args.ckpt)
    ldm_unet = {k[len("model.diffusion_model."):]: v for k, v in ldm.items() if k.startswith("model.diffusion_model.")}
    expected = expected_diffusers_shapes()

    targets, unmapped_ldm = {}, []
    for key in ldm_unet:
        full = "model.diffusion_model." + key
        target = map_ldm_key(full)
        if target is None:
            target = map_block_key(key)
        if target is None:
            unmapped_ldm.append(key)
        else:
            targets.setdefault(target, []).append(key)

    targets_inv = {ldm_key: t for t, ks in targets.items() for ldm_key in ks}
    collisions = {t: ks for t, ks in targets.items() if len(ks) > 1}
    missing = [k for k in expected if k not in targets]
    extra = [t for t in targets if t not in expected]
    shape_bad = [
        (t, ldm_unet[targets[t][0]], expected[t])
        for t in targets if t in expected and ldm_unet[targets[t][0]] != expected[t]
    ]

    if args.write:
        from safetensors import safe_open
        from safetensors.torch import save_file

        out = {}
        with safe_open(args.ckpt, framework="pt", device="cpu") as f:
            for key in ldm_unet:
                out[targets_inv[key]] = f.get_tensor("model.diffusion_model." + key)
        save_file(out, args.write, metadata={"format": "pt"})
        print(f"wrote {len(out)} tensors -> {args.write}")

    print(f"ldm unet keys: {len(ldm_unet)}  mapped: {len(ldm_unet) - len(unmapped_ldm)}  unmapped: {len(unmapped_ldm)}")
    print(f"diffusers expected: {len(expected)}  covered: {len(expected) - len(missing)}  missing: {len(missing)}")
    print(f"collisions: {len(collisions)}  extra (mapped but not in diffusers): {len(extra)}  shape mismatches: {len(shape_bad)}")
    for title, items in [("unmapped LDM", unmapped_ldm), ("missing diffusers", missing),
                         ("extra targets", extra), ("shape mismatch", shape_bad)]:
        if items:
            print(f"--- first {min(len(items), 8)} {title}:")
            for it in items[:8]:
                print("   ", it)


if __name__ == "__main__":
    main()
