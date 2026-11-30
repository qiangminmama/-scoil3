"""Convert SV3D-p (camera-conditioned) UNet weights to the diffusers layout.

SV3D-p differs from SV3D-u only in its label embedding: cond_aug (256) plus
polar (512) and azimuth (512) angle embeddings give a 1280-dim vector. The
block layout and key names are shared, so the mapping in sv3d_u_convert is
reused; only projection_class_embeddings_input_dim changes.

The angle embeddings have no parameters (sinusoidal Timesteps), so the diffusers
state dict is unchanged except for the add_embedding input width.

  python tools/sv3d_p_convert.py --ckpt D:/AI/models/sv3d/sv3d_p.safetensors --out D:/AI/models/sv3d/p_unet
"""
import argparse
import copy
import json
import struct
from pathlib import Path

import numpy as np
import torch
from diffusers import UNetSpatioTemporalConditionModel
from safetensors.torch import save_file

import importlib.util

HERE = Path(__file__).resolve().parent
_spec = importlib.util.spec_from_file_location("sv3d_u_convert", HERE / "sv3d_u_convert.py")
u = importlib.util.module_from_spec(_spec)
_spec.loader.exec_module(u)

CONFIG_P = copy.deepcopy(u.CONFIG)
CONFIG_P["projection_class_embeddings_input_dim"] = 1280


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--ckpt", required=True)
    ap.add_argument("--out", required=True)
    ap.add_argument("--fp16", action="store_true")
    args = ap.parse_args()

    header = u.read_safetensors_header(args.ckpt)
    ldm_unet = {k[len("model.diffusion_model."):]: v for k, v in header.items()
                if k.startswith("model.diffusion_model.")}

    with torch.device("meta"):
        expected = {k: tuple(v.shape) for k, v in
                    UNetSpatioTemporalConditionModel(**CONFIG_P).state_dict().items()}

    targets = {}
    unmapped = []
    for key in ldm_unet:
        full = "model.diffusion_model." + key
        target = u.map_ldm_key(full) or u.map_block_key(key)
        if target is None:
            unmapped.append(key)
        else:
            targets.setdefault(target, []).append(key)

    missing = [k for k in expected if k not in targets]
    extra = [t for t in targets if t not in expected]
    bad = [(t, ldm_unet[targets[t][0]], expected[t]) for t in targets
           if t in expected and tuple(ldm_unet[targets[t][0]]) != expected[t]]
    collisions = [t for t, ks in targets.items() if len(ks) > 1]
    print(f"ldm unet keys {len(ldm_unet)}  mapped {len(targets)}  expected {len(expected)}")
    print(f"unmapped {len(unmapped)}  missing {len(missing)}  extra {len(extra)}  "
          f"shape {len(bad)}  collisions {len(collisions)}")
    for title, items in [("unmapped", unmapped), ("missing", missing), ("extra", extra), ("shape", bad)]:
        for it in items[:6]:
            print("  ", title, it)
    if unmapped or missing or extra or bad or collisions:
        raise SystemExit("ALIGNMENT FAILED")
    print("ALIGNMENT OK")

    out = Path(args.out) / "unet"
    out.mkdir(parents=True, exist_ok=True)
    dtypes = {"F16": np.float16, "F32": np.float32, "BF16": None}
    raw_header = read_raw_header(args.ckpt)
    base, meta = raw_header
    sd = {}
    with open(args.ckpt, "rb") as fh:
        for t, ks in targets.items():
            name = "model.diffusion_model." + ks[0]
            info = meta[name]
            start, end = info["data_offsets"]
            fh.seek(base + start)
            arr = np.frombuffer(fh.read(end - start), dtype=dtypes[info["dtype"]]).reshape(info["shape"])
            tensor = torch.from_numpy(arr.astype(np.float16 if args.fp16 else np.float32, copy=True))
            sd[t] = tensor.contiguous()
    save_file(sd, out / "diffusion_pytorch_model.safetensors")
    print("WROTE", out)


def read_raw_header(path):
    with open(path, "rb") as fh:
        n = struct.unpack("<Q", fh.read(8))[0]
        meta = json.loads(fh.read(n).decode("utf-8"))
    meta.pop("__metadata__", None)
    return 8 + n, meta


if __name__ == "__main__":
    main()
