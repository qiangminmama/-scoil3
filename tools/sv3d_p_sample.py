"""SV3D-p sampler: camera-conditioned 21-frame orbit (polar + azimuth per frame).

Follows the reference pipeline (sv3d-diffusers StableVideo3DDiffusionPipeline):
  * added_time_ids = [cond_aug, polars_rad, azimuths_rad]; cond_aug uses a 256-dim
    sinusoid, each angle a 512-dim sinusoid, concatenated to the 1280-dim label input
  * CFG: the unconditional branch zeroes image latents and CLIP embedding but keeps the
    same angle conditioning
  * triangle guidance per frame, eps = uncond + g * (cond - uncond)
  * noise_aug_strength 1e-5 (the reference default), not the SV3D-u 0.02

  python tools/sv3d_p_sample.py --unet-root D:/AI/models/sv3d/p --image D:/AI/tmp/hero_obj.png --out D:/AI/tmp/sv3d_p_obj
"""
import argparse
import json
from pathlib import Path

import numpy as np
import torch
from diffusers import AutoencoderKLTemporalDecoder, EulerDiscreteScheduler
from PIL import Image
from transformers import CLIPImageProcessor, CLIPVisionModelWithProjection

import importlib.util


def _load(name, file):
    spec = importlib.util.spec_from_file_location(name, Path(__file__).resolve().parent / file)
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    return mod


conv = _load("sv3d_p_convert", "sv3d_p_convert.py")
base = _load("sv3d_sample_cfg", "sv3d_sample_cfg.py")
SV3DUNet = _load("sv3d_p_unet", "sv3d_p_unet.py").SV3DUNetSpatioTemporalConditionModel
CONFIG_P = conv.CONFIG_P


def triangle_guidance(frames, lo, hi):
    up = torch.linspace(lo, hi, frames // 2 + 1)[1:]
    down = torch.linspace(hi, lo, frames - frames // 2 + 1)[1:]
    return torch.cat([up, down])


def decode_orbit(vae, latents, scale, chunk_size):
    """Yield frames in camera order with neighbouring latents at chunk edges."""
    count = latents.shape[1]
    for start in range(0, count, chunk_size):
        stop = min(start + chunk_size, count)
        # An orbit wraps at 360 degrees. Give each output temporal context
        # across the seam too. Modulo indexing also handles short final chunks.
        indices = [i % count for i in range(start - 1, stop + 1)]
        window = latents[0, indices].float() / scale
        decoded = vae.decode(window, num_frames=len(indices), return_dict=False)[0][1:-1]
        if not torch.isfinite(decoded).all():
            raise ValueError(f"Non-finite decoded pixels at frames {start}..{stop - 1}")
        pixels = ((decoded.clamp(-1, 1) + 1) * 127.5).round().byte()
        yield from pixels.permute(0, 2, 3, 1).cpu().numpy()


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--unet-root", default="/opt/wm/weights/sv3d/p")
    ap.add_argument("--root", default="/opt/wm/weights/sv3d/base")
    ap.add_argument("--vae-dir", default="/opt/wm/weights/svd/vae")
    ap.add_argument("--image", required=True)
    ap.add_argument("--out", required=True)
    ap.add_argument("--size", type=int, default=576)
    ap.add_argument("--steps", type=int, default=50)
    ap.add_argument("--frames", type=int, default=21)
    ap.add_argument("--elevation", type=float, default=0.0)
    ap.add_argument("--az-offset", type=float, default=0.0, help="degrees; shifts the orbit to fill gaps")
    ap.add_argument("--min-guidance", type=float, default=1.0)
    ap.add_argument("--max-guidance", type=float, default=2.5)
    ap.add_argument("--cond-aug", type=float, default=1e-5)
    ap.add_argument("--seed", type=int, default=42)
    ap.add_argument("--scheduler-config", default="/opt/wm/weights/sv3d/scheduler_config.json")
    ap.add_argument("--decode-chunk", type=int, default=3,
                    help="output frames per temporal VAE call, plus two context frames")
    args = ap.parse_args()
    if args.decode_chunk < 1 or args.frames < 1:
        ap.error("--decode-chunk and --frames must be positive")

    root = Path(args.root)
    out = Path(args.out)
    out.mkdir(parents=True, exist_ok=True)
    device, dtype = "cuda", torch.float16
    F = args.frames

    unet = SV3DUNet(**CONFIG_P)
    unet_path = Path(args.unet_root) / "unet" / "diffusion_pytorch_model.safetensors"
    if not unet_path.exists():
        unet_path = Path(args.unet_root) / "unet" / "diffusion_pytorch_model.fp16.safetensors"
    unet = base.load_strict(unet.half(), unet_path)
    unet = unet.to(device, dtype).eval()
    clip = base.load_strict(CLIPVisionModelWithProjection(base.conv.CLIP_CONFIG).half(),
                            root / "image_encoder" / ("model.fp16.safetensors" if (root / "image_encoder" / "model.fp16.safetensors").exists() else "model.safetensors")).to(device, dtype).eval()
    vae = AutoencoderKLTemporalDecoder.from_pretrained(
        args.vae_dir, torch_dtype=torch.float32, low_cpu_mem_usage=False).to(device).eval()
    sf = float(vae.config.scaling_factor)
    scheduler = EulerDiscreteScheduler.from_config(
        json.loads(Path(args.scheduler_config).read_text(encoding="utf-8")))

    image = Image.open(args.image).convert("RGB").resize((args.size, args.size), Image.LANCZOS)
    ref = np.asarray(image)
    fe = CLIPImageProcessor.from_pretrained(str(root / "image_encoder"))

    polars = np.deg2rad(np.full(F, 90.0 - args.elevation))
    az = np.deg2rad((np.linspace(0, 360, F + 1)[1:] + args.az_offset) % 360)
    # Keep the sampled azimuths exactly as generated: frame_j is conditioned on
    # az[j].  The old code re-zeroed the last frame and re-sorted, which silently
    # cancelled --az-offset (every ring ended up on the same 21 azimuths) and
    # shifted the labels by one slot.
    az = np.mod(az, 2 * np.pi)

    with torch.no_grad():
        embeds = clip(**fe(images=image, return_tensors="pt").to(device, dtype)).image_embeds.unsqueeze(1)
        px = torch.from_numpy(ref.astype(np.float32) / 127.5 - 1.0).permute(2, 0, 1)[None].to(device, dtype)
        g = torch.Generator(device=device).manual_seed(args.seed)
        px_aug = px + args.cond_aug * torch.randn(px.shape, generator=g, device=device, dtype=px.dtype)
        z_raw = vae.encode(px_aug.to(torch.float32)).latent_dist.mode()

        cond_lat = z_raw.unsqueeze(1).repeat(1, F, 1, 1, 1).to(dtype)
        zero_lat = torch.zeros_like(cond_lat)
        emb_uncond = torch.zeros_like(embeds)

        ids = [
            torch.full((1, F), args.cond_aug, device=device, dtype=dtype),
            torch.tensor(polars, dtype=dtype, device=device)[None],
            torch.tensor(az, dtype=dtype, device=device)[None],
        ]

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
                         added_time_ids=ids, return_dict=False)[0].float()
            eps_u = unet(torch.cat([x_in, zero_lat], dim=2), t, encoder_hidden_states=emb_uncond,
                         added_time_ids=ids, return_dict=False)[0].float()
        eps = eps_u + guide * (eps_c - eps_u)
        latents = scheduler.step(eps, t, latents).prev_sample
        if i % 10 == 0 or i == len(scheduler.timesteps) - 1:
            print(f"step {i + 1}/{len(scheduler.timesteps)}", flush=True)

    # The denoiser and CLIP are no longer needed during float32 temporal decode.
    del unet, clip
    with torch.no_grad():
        for index, pixels in enumerate(decode_orbit(vae, latents, sf, args.decode_chunk)):
            Image.fromarray(pixels).save(out / f"frame_{index:02d}.png")

    (out / "metrics.json").write_text(json.dumps({
        "model": "sv3d_p", "decodeChunk": args.decode_chunk, "vaeDtype": "float32", "steps": args.steps, "frames": F,
        "guidance": [args.min_guidance, args.max_guidance], "condAug": args.cond_aug,
        "elevation": args.elevation, "azOffset": args.az_offset,
        "polarsDeg": [round(float(np.rad2deg(p)), 4) for p in polars],
        "azimuthsDeg": [round(float(np.rad2deg(a)) % 360.0, 4) for a in az],
        "frameOrder": [f"frame_{i:02d}.png" for i in range(F)],
    }, indent=2), encoding="utf-8")
    print("SAMPLE_DONE", flush=True)


if __name__ == "__main__":
    main()
