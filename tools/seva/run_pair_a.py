"""Condition Stable Virtual Camera on several real photos with given poses on GPU host A.

run_a.py drives `img2trajvid_s-prob`: one image plus a preset orbit, which upstream
restricts to single-view conditioning. This script drives the `img2trajvid` task
directly instead: every reference photo, target camera and anchor camera is supplied
by the caller, so front-and-back references need no pose estimation. Same runtime
patches as run_a.py (offline weights, fp16 denoiser, and only one of {denoiser} /
{VAE + CLIP} on the GPU at a time).

Usage on A:
  /opt/wm/venv/bin/python run_pair_a.py --scene <dir> --name <run-name> [--chunk_strategy interp] [--passes 1|2]

Scene directory (built locally by tools/seva/build_pair_scene.py):
  scene.json
    inputs   [{"file": "000.png", "c2w": 4x4, "K": 3x3}, ...]   reference photos, used as conditioning
    targets  [{"c2w": 4x4, "K": 3x3}, ...]                      cameras to render
  c2w  camera-to-world, OpenCV axes (x right, y down, z forward); any world frame and scale
  K    pinhole intrinsics, in pixels of the image it belongs to

Output: <work_root>/<name>/out/samples-rgb/NNN.png (one per target, in order) and run.json.
"""
import argparse
import json
import os
import sys
import time
import types
from pathlib import Path

import numpy as np
import torch

W = Path("/opt/wm/weights/seva")
SRC = Path("/opt/wm/src/stable-virtual-camera")
BASE = Path("/opt/wm/seva")
os.environ["HF_HUB_OFFLINE"] = "1"
os.environ.setdefault("PYTORCH_CUDA_ALLOC_CONF", "expandable_segments:True")

ap = argparse.ArgumentParser()
ap.add_argument("--scene", required=True, help="directory holding scene.json and the input photos")
ap.add_argument("--name", default=time.strftime("run-%H%M%S"))
ap.add_argument("--L_short", type=int, default=576)
ap.add_argument("--chunk_strategy", default="interp",
    help="interp: the photos condition the first pass only; interp-gt: every second-pass "
         "forward also sees the photos")
ap.add_argument("--passes", type=int, default=2, choices=(1, 2),
    help="2: coarse trajectory pass, then refinement; 1: no coarse pass, every forward "
         "sees the photos (chunk strategy gt)")
ap.add_argument("--camera_scale", type=float, default=2.0)
ap.add_argument("--cfg", default="4.0,2.0")
ap.add_argument("--seed", type=int, default=23)
ap.add_argument("--num_steps", type=int, default=50)
ap.add_argument("--work_root", default=str(BASE / "pair-runs"))
args = ap.parse_args()
if args.L_short < 576 or args.L_short % 64:
    ap.error("--L_short must be a multiple of 64 and at least 576")
if args.chunk_strategy not in ("interp", "interp-gt"):
    ap.error("--chunk_strategy must be interp or interp-gt")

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

import demo  # noqa: E402  (builds AE + CLIP on cuda at import)

demo.AE.cpu()
demo.CONDITIONER.cpu()
torch.cuda.empty_cache()
import seva.eval as ev  # noqa: E402

# --- patch 4: VRAM residency -------------------------------------------------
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

# --- scene ---------------------------------------------------------------------
scene_dir = Path(args.scene).resolve()
scene = json.loads((scene_dir / "scene.json").read_text())
inputs, targets = scene["inputs"], scene["targets"]
num_inputs, num_targets = len(inputs), len(targets)
frames = inputs + targets
c2ws = torch.stack([torch.tensor(f["c2w"], dtype=torch.float32) for f in frames])
Ks = torch.stack([torch.tensor(f["K"], dtype=torch.float32) for f in frames])

version_dict = {
    "H": args.L_short, "W": args.L_short, "T": 21, "C": 4, "f": 8,
    "options": {
        "chunk_strategy": args.chunk_strategy,
        "video_save_fps": 30.0,
        "beta_linear_start": 5e-6,
        "log_snr_shift": 2.4,
        "guider_types": [1, 2],
        # fire would parse "4.0,2.0" into a tuple; calling run_one_scene directly does not.
        "cfg": [float(c) for c in args.cfg.split(",")],
        "camera_scale": args.camera_scale,
        "num_steps": args.num_steps,
        "cfg_min": 1.2,
        "encoding_t": 1,
        "decoding_t": 1,
        "L_short": args.L_short,
        "save_first_pass": False,
        "save_second_pass": False,
    },
}

# infer_prior_stats rewrites version_dict["T"] to [first pass, second pass] lengths.
num_anchors = ev.infer_prior_stats(
    version_dict["T"], num_inputs, num_total_frames=num_targets, version_dict=version_dict,
)
if args.passes == 1:
    # Without a coarse pass, `gt` opens every forward with the real photos. There is
    # then one context length, so one guider: the demo's defaults for single-pass tasks.
    version_dict["options"]["chunk_strategy"] = "gt"
    version_dict["options"]["guider_types"] = [1]
    version_dict["options"]["cfg"] = [2.0]
    anchor_indices, anchor_c2ws, anchor_Ks, use_traj_prior = [], None, None, False
else:
    # Anchors are target cameras spread evenly along the trajectory; order matters for `interp`.
    anchor_indices = np.linspace(num_inputs, num_inputs + num_targets - 1, num_anchors).tolist()
    anchor_c2ws = c2ws[[round(ind) for ind in anchor_indices]]
    anchor_Ks = Ks[[round(ind) for ind in anchor_indices]]
    use_traj_prior = True

image_cond = {
    "img": [str(scene_dir / f["file"]) for f in inputs] + [None] * num_targets,
    "input_indices": list(range(num_inputs)),
    "prior_indices": anchor_indices,
}
camera_cond = {
    "c2w": c2ws,
    "K": Ks,
    "input_indices": list(range(num_inputs + num_targets)),
}

model = demo.SGMWrapper(
    demo.load_model(model_version=1.1, pretrained_model_name_or_path=str(W),
                    weight_name="modelv1.1.safetensors", device="cpu", verbose=True).eval()
).to("cuda")

work = Path(args.work_root) / args.name
out = work / "out"
out.mkdir(parents=True, exist_ok=True)
os.chdir(work)

torch.cuda.reset_peak_memory_stats()
t0 = time.time()
print(
    f"SEVA pair: inputs={num_inputs} targets={num_targets} anchors={num_anchors} "
    f"T={version_dict['T']} passes={args.passes} chunk_strategy={version_dict['options']['chunk_strategy']} "
    f"camera_scale={args.camera_scale} L_short={args.L_short} seed={args.seed}",
    flush=True,
)
for _ in ev.run_one_scene(
    task="img2trajvid",
    version_dict=version_dict,
    model=model,
    ae=demo.AE,
    conditioner=demo.CONDITIONER,
    denoiser=demo.DENOISER,
    image_cond=image_cond,
    camera_cond=camera_cond,
    save_path=str(out),
    use_traj_prior=use_traj_prior,
    traj_prior_c2ws=anchor_c2ws,
    traj_prior_Ks=anchor_Ks,
    seed=args.seed,
):
    pass

frame_files = sorted((out / "samples-rgb").glob("*.png"))
if len(frame_files) != num_targets:
    raise RuntimeError(f"expected {num_targets} target frames, found {len(frame_files)}")

report = {
    "scene": scene.get("name", scene_dir.name), "inputs": [f["file"] for f in inputs],
    "num_inputs": num_inputs, "num_targets": num_targets, "num_anchors": num_anchors,
    "passes": args.passes,
    "chunk_strategy": version_dict["options"]["chunk_strategy"], "camera_scale": args.camera_scale,
    "cfg": args.cfg, "L_short": args.L_short, "seed": args.seed,
    "T": version_dict["T"], "H": version_dict["H"], "W": version_dict["W"],
    "seconds": round(time.time() - t0, 1),
    "vram_peak_gb": round(torch.cuda.max_memory_allocated() / 1e9, 2),
    "gpu": torch.cuda.get_device_name(0), "torch": torch.__version__,
}
(work / "run.json").write_text(json.dumps(report, indent=2))
print(json.dumps(report, indent=2))
print("SEVA_PAIR_DONE")
