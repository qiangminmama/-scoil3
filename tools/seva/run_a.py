"""Run Stable Virtual Camera (img2trajvid_s-prob) on one image on GPU host A (RTX 3080 10 GB).

Same runtime patches as tools/seva/run_local.py, with A paths and fully offline weights:
  * VAE from /opt/wm/weights/seva/sd21-vae (community re-upload of SD2.1-base VAE).
  * CLIP ViT-H/14 from /opt/wm/weights/seva/clip/open_clip_model.safetensors.
  * gradio is only used for a type annotation in seva.sampling -> stubbed.
  * SDPA may fall back from FlashAttention to the efficient/math kernels.
  * Denoiser in fp16 and only one of {denoiser} / {VAE + CLIP} on the GPU at a time.

Usage on A:
  /opt/wm/venv/bin/python /opt/wm/seva/run_a.py --image <png> [--name run1] [--num_targets 20]
  Defaults to a 40-degree local orbit (instead of stock full 360-degree sweep); use --orbit_degrees to override.
Outputs: /opt/wm/seva/runs/<name>/  (first-pass/, second-pass/, final out/..., run.json); last line SEVA_RUN_DONE
"""
import argparse
import json
import os
import shutil
import sys
import time
import types
from pathlib import Path

import torch
from PIL import Image

W = Path("/opt/wm/weights/seva")
SRC = Path("/opt/wm/src/stable-virtual-camera")
BASE = Path("/opt/wm/seva")
os.environ["HF_HUB_OFFLINE"] = "1"
os.environ.setdefault("PYTORCH_CUDA_ALLOC_CONF", "expandable_segments:True")

ap = argparse.ArgumentParser()
ap.add_argument("--image", required=True)
ap.add_argument("--name", default=time.strftime("run-%H%M%S"))
ap.add_argument("--num_targets", type=int, default=23)
ap.add_argument("--traj", default="orbit")
ap.add_argument("--orbit_degrees", type=float, default=40.0,
    help="single-reference baseline; larger arcs are experimental and may duplicate the subject",
)
ap.add_argument("--orbit_direction", choices=("cw", "ccw"), default="cw",
    help="which way the arc leaves the reference camera; run one of each and merge "
         "for a two-sided orbit that never gets far from the reference image",
)
ap.add_argument("--window", type=int, default=10,
    help="frames per forward pass for both sampling passes (model default 21). Keyframes "
         "past the 9th in one first-pass forward lose the reference face, so 10 keeps them all",
)
ap.add_argument("--cfg", default="4.0,2.0")
ap.add_argument("--camera_scale", type=float, default=2.0)
ap.add_argument("--L_short", type=int, default=576)
ap.add_argument("--chunk_strategy", choices=("interp", "interp-gt"), default="interp-gt")
ap.add_argument("--num_steps", type=int, default=50,
    help="denoising steps per sampling pass; more steps cost time, not VRAM")
ap.add_argument("--num_prior_frames_ratio", type=float, default=1.0,
    help="upstream knob for sudden-jump artifacts (1.0-1.5)")
ap.add_argument("--save_pass_diagnostics", action="store_true",
    help="keep the first and second sampling passes on disk for debugging",
)
ap.add_argument("--seed", type=int, default=23)
ap.add_argument("--compare_id", help="stable comparison label saved with this run")
args = ap.parse_args()
if args.L_short < 576 or args.L_short % 64:
    ap.error("--L_short must be a multiple of 64 and at least 576")
if args.traj == "orbit" and not 0 < args.orbit_degrees <= 360:
    ap.error("--orbit_degrees must be in the interval (0, 360]")
if args.num_targets < 2:
    ap.error("--num_targets must be at least 2 for multi-view reconstruction")

sys.path.insert(0, str(SRC))

# --- patch 0: gradio stub (annotation-only use) -----------------------------
if "gradio" not in sys.modules:
    try:
        import gradio  # noqa: F401
    except ImportError:
        _gr = types.ModuleType("gradio")
        _gr.Progress = type("Progress", (), {})
        sys.modules["gradio"] = _gr

# --- patch 1: VAE from local dir ---------------------------------------------
import diffusers.models  # noqa: E402

_orig_vae = diffusers.models.AutoencoderKL.from_pretrained.__func__


def _vae_from_pretrained(cls, repo, *a, **kw):
    if repo == "stabilityai/stable-diffusion-2-1-base":
        repo = str(W / "sd21-vae")
        kw["use_safetensors"] = True
    return _orig_vae(cls, repo, *a, **kw)


diffusers.models.AutoencoderKL.from_pretrained = classmethod(_vae_from_pretrained)

# --- patch 2: CLIP from local safetensors -----------------------------------
import open_clip  # noqa: E402

_orig_clip = open_clip.create_model_and_transforms


def _clip(name, pretrained=None, *a, **kw):
    if name == "ViT-H-14" and pretrained == "laion2b_s32b_b79k":
        pretrained = str(W / "clip" / "open_clip_model.safetensors")
    return _orig_clip(name, pretrained=pretrained, *a, **kw)


open_clip.create_model_and_transforms = _clip

# --- patch 3: allow non-flash SDPA kernels ----------------------------------
import seva.modules.transformer as tr  # noqa: E402
from torch.nn.attention import SDPBackend, sdpa_kernel  # noqa: E402

tr.sdpa_kernel = lambda _backend: sdpa_kernel(
    [SDPBackend.FLASH_ATTENTION, SDPBackend.EFFICIENT_ATTENTION, SDPBackend.MATH])

# Import demo only after dependency and offline weight-loader patches.
# The orbit arc is applied at the trajectory primitive below, rather than the
# preset wrapper, whose signature differs across upstream revisions.
import seva.geometry as seva_geometry  # noqa: E402
_original_get_arc_horizontal_w2cs = seva_geometry.get_arc_horizontal_w2cs


def _bounded_arc_horizontal_w2cs(*a, **kw):
    kw["degree"] = args.orbit_degrees
    kw["clockwise"] = args.orbit_direction == "cw"
    return _original_get_arc_horizontal_w2cs(*a, **kw)


seva_geometry.get_arc_horizontal_w2cs = _bounded_arc_horizontal_w2cs
import demo as seva_demo  # noqa: E402

# --- patch 4: VRAM residency -------------------------------------------------
BASE.mkdir(parents=True, exist_ok=True)
os.chdir(BASE)
import seva.eval as ev  # noqa: E402

t_import = time.time()
import demo  # noqa: E402  (builds AE + CLIP on cuda at import)

demo.AE.cpu()
demo.CONDITIONER.cpu()
torch.cuda.empty_cache()
_registry = {}


class LowVramWrapper(demo.SGMWrapper):
    def __init__(self, module):
        super().__init__(module.half())
        _registry["model"] = self

    def to(self, *a, **kw):  # main() calls .to(cuda) once; defer until sampling
        if not _registry.get("placed"):
            _registry["placed"] = True
            return self
        return super().to(*a, **kw)


demo.SGMWrapper = LowVramWrapper


def _load(m, device="cuda"):
    model = _registry.get("model")
    if m is model:
        demo.AE.cpu()
        demo.CONDITIONER.cpu()
    elif model is not None:
        torch.nn.Module.to(model, "cpu")
    torch.cuda.empty_cache()
    torch.nn.Module.to(m, device)


def _unload(m):
    torch.nn.Module.to(m, "cpu")
    torch.cuda.empty_cache()


ev.load_model = _load
ev.set_lowvram_mode(True)
ev.unload_model = _unload

# --- run ---------------------------------------------------------------------
work = BASE / "runs" / args.name
inp_dir = work / "input"
inp_dir.mkdir(parents=True, exist_ok=True)
scene = inp_dir / "scene.png"
shutil.copyfile(args.image, scene)

torch.cuda.reset_peak_memory_stats()
t0 = time.time()
print(
    f"SEVA generation: task=img2trajvid_s-prob traj={args.traj} "
    f"orbit_degrees={args.orbit_degrees if args.traj == 'orbit' else 'n/a'} "
    f"targets={args.num_targets} camera_scale={args.camera_scale} seed={args.seed} "
    f"chunk_strategy={args.chunk_strategy} save_pass_diagnostics={args.save_pass_diagnostics}",
    flush=True,
)
demo.WORK_DIR = str(work / "out")
demo.main(
    data_path=str(inp_dir),
    data_items="scene.png",
    task="img2trajvid_s-prob",
    pretrained_model_name_or_path=str(W),
    weight_name="modelv1.1.safetensors",
    use_traj_prior=True,
    seed=args.seed,
    replace_or_include_input=True,
    traj_prior=args.traj,
    # fire would parse "4.0,2.0" into a tuple; calling main() directly does not.
    cfg=tuple(float(c) for c in args.cfg.split(",")),
    T=args.window,
    guider_types=(1, 2),
    num_targets=args.num_targets,
    L_short=args.L_short,
    chunk_strategy=args.chunk_strategy,
    num_steps=args.num_steps,
    num_prior_frames_ratio=args.num_prior_frames_ratio,
    camera_scale=args.camera_scale,
    save_first_pass=args.save_pass_diagnostics,
    save_second_pass=args.save_pass_diagnostics,
)
frame_files = sorted((work / "out" / "img2trajvid_s-prob" / "scene" / "samples-rgb").glob("*.png"))
if len(frame_files) != args.num_targets + 1:
    raise RuntimeError(f"expected {args.num_targets + 1} final frames, found {len(frame_files)}")
with Image.open(frame_files[0]) as first_frame:
    frame_width, frame_height = first_frame.size
if frame_width < args.L_short or min(frame_width, frame_height) != args.L_short:
    raise RuntimeError(f"SEVA output resolution {frame_width}x{frame_height} does not match requested short side {args.L_short}")

report = {
    "image": str(args.image), "traj": args.traj,
    "orbit_degrees": args.orbit_degrees if args.traj == "orbit" else None,
    "orbit_direction": args.orbit_direction if args.traj == "orbit" else None,
    "window": args.window,
    "num_targets": args.num_targets,
    "cfg": args.cfg, "camera_scale": args.camera_scale, "L_short": args.L_short,
    "chunk_strategy": args.chunk_strategy,
    "num_steps": args.num_steps,
    "num_prior_frames_ratio": args.num_prior_frames_ratio,
    "save_pass_diagnostics": args.save_pass_diagnostics,
    "frame_count": args.num_targets + 1,
    "frame_width": frame_width, "frame_height": frame_height,
    "seed": args.seed,
    "seconds": round(time.time() - t0, 1), "load_seconds": round(t0 - t_import, 1),
    "vram_peak_gb": round(torch.cuda.max_memory_allocated() / 1e9, 2),
    "gpu": torch.cuda.get_device_name(0), "torch": torch.__version__,
}
(work / "run.json").write_text(json.dumps(report, indent=2))
print(json.dumps(report, indent=2))
print("SEVA_RUN_DONE")
