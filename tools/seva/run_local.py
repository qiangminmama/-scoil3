"""Run Stable Virtual Camera on a single image on a low-VRAM Windows GPU.

Adaptations to upstream demo.py (applied as runtime patches, upstream files untouched):
  * stabilityai/stable-diffusion-2-1-base was removed from the Hub; the VAE is
    loaded from a community re-upload (safetensors only).
  * CLIP ViT-H/14 is loaded from the locally cached open_clip safetensors file.
  * Windows PyTorch wheels may lack FlashAttention; SDPA may fall back to the
    memory-efficient or math kernel.
  * The 1.3B denoiser is stored in fp16 (upstream already computes under
    fp16 autocast) and only one of {denoiser} / {VAE + CLIP} sits on the GPU
    at a time, so peak VRAM stays near 4-5 GB.

Usage (from repo root, with the SEVA venv):
  .runtime\\seva\\venv\\Scripts\\python.exe tools\\seva\\run_local.py --image <png> [--name run1]
      [--num_targets 20] [--traj orbit] [--cfg 4.0,2.0] [--camera_scale 2.0] [--seed 23]
Outputs: .runtime/seva/runs/<name>/  (frames, transforms.json, video, run.json)
"""
import argparse
import json
import os
import shutil
import sys
import time
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
BASE = ROOT / ".runtime" / "seva"
SRC = BASE / "src" / "stable-virtual-camera"
WEIGHTS_DIR = BASE  # contains modelv1.1.safetensors
HF_CACHE = BASE / "hf" / "hub"
os.environ.setdefault("HF_ENDPOINT", "https://hf-mirror.com")
os.environ.setdefault("HF_HOME", str(BASE / "hf"))
# Everything below is already in HF_CACHE; never touch the network at run time.
os.environ["HF_HUB_OFFLINE"] = "1"
os.environ["TRANSFORMERS_OFFLINE"] = "1"


def _cached_snapshot(repo_dir: str, filename: str) -> str | None:
    """Return the local snapshot path for a file inside a cached HF repo."""
    snaps = HF_CACHE / repo_dir / "snapshots"
    if not snaps.is_dir():
        return None
    for snapshot in sorted(snaps.iterdir(), reverse=True):
        candidate = snapshot / filename
        if candidate.is_file():
            return str(candidate)
    return None


VAE_DIR = _cached_snapshot("models--Manojb--stable-diffusion-2-1-base", "vae/config.json")
if VAE_DIR:
    VAE_DIR = str(Path(VAE_DIR).parent)
CLIP_FILE = _cached_snapshot(
    "models--laion--CLIP-ViT-H-14-laion2B-s32B-b79K", "open_clip_model.safetensors"
)
if not VAE_DIR:
    raise SystemExit("local VAE snapshot missing under .runtime/seva/hf/hub")
if not CLIP_FILE:
    raise SystemExit("local CLIP snapshot missing under .runtime/seva/hf/hub")

ap = argparse.ArgumentParser()
ap.add_argument("--image", required=True)
ap.add_argument("--name", default=time.strftime("run-%H%M%S"))
ap.add_argument("--num_targets", type=int, default=23)
ap.add_argument("--traj", default="orbit")
ap.add_argument("--orbit_degrees", type=float, default=40.0,
    help="total arc of the orbit; large arcs make SEVA invent the unseen side",
)
ap.add_argument("--cfg", default="4.0,2.0")
ap.add_argument("--camera_scale", type=float, default=2.0)
ap.add_argument("--L_short", type=int, default=576)
ap.add_argument("--T", default="21",
    help="frames per sampling window; smaller = more chunks, less VRAM. "
         "Pass 'a,b' for different first/second pass windows.",
)
ap.add_argument("--num_prior_frames_ratio", type=float, default=1.0,
    help="upstream's knob for 'sudden jump' artifacts (1.0-1.5)",
)
ap.add_argument("--chunk_strategy", choices=("interp", "interp-gt", "nearest-gt", "gt"),
    default="interp-gt")
ap.add_argument("--save_pass_diagnostics", action="store_true",
    help="keep the first and second sampling passes on disk",
)
ap.add_argument("--weights", default="",
    help="checkpoint inside .runtime/seva; defaults to the fp16 copy when present",
)
ap.add_argument("--seed", type=int, default=23)
args = ap.parse_args()
if not args.weights:
    fp16 = WEIGHTS_DIR / "modelv1.1.fp16.safetensors"
    args.weights = fp16.name if fp16.is_file() else "modelv1.1.safetensors"
# demo.py chdirs into .runtime/seva, so resolve user paths before that happens.
args.image = str(Path(args.image).resolve())
if args.traj == "orbit" and not 0 < args.orbit_degrees <= 360:
    ap.error("--orbit_degrees must be in the interval (0, 360]")
# demo.main expects an int (it does `T - 1`), or a pair for the two passes.
_T = [int(t) for t in str(args.T).split(",")]
T_VALUE = _T[0] if len(_T) == 1 else tuple(_T)

sys.path.insert(0, str(SRC))
import types  # noqa: E402

# --- patch 0: gradio stub ----------------------------------------------------
# seva.sampling imports gradio only for a Progress type annotation, but the
# local venv does not ship it (it drags in a huge dependency tree).
if "gradio" not in sys.modules:
    try:
        import gradio  # noqa: F401
    except ImportError:
        _gr = types.ModuleType("gradio")
        _gr.Progress = type("Progress", (), {})
        sys.modules["gradio"] = _gr

import torch  # noqa: E402

# --- patch 1: VAE source ---------------------------------------------------
import diffusers.models  # noqa: E402

_orig_vae = diffusers.models.AutoencoderKL.from_pretrained.__func__


def _vae_from_pretrained(cls, repo, *a, **kw):
    if repo in ("stabilityai/stable-diffusion-2-1-base", "Manojb/stable-diffusion-2-1-base"):
        repo = VAE_DIR
        kw["use_safetensors"] = True
    return _orig_vae(cls, repo, *a, **kw)


diffusers.models.AutoencoderKL.from_pretrained = classmethod(_vae_from_pretrained)

# --- patch 2: CLIP from local safetensors -----------------------------------
import open_clip  # noqa: E402

_orig_clip = open_clip.create_model_and_transforms


def _clip(name, pretrained=None, *a, **kw):
    if name == "ViT-H-14" and pretrained == "laion2b_s32b_b79k":
        pretrained = CLIP_FILE
    return _orig_clip(name, pretrained=pretrained, *a, **kw)


open_clip.create_model_and_transforms = _clip

# --- patch 3: allow non-flash SDPA kernels ----------------------------------
import seva.modules.transformer as tr  # noqa: E402
from torch.nn.attention import SDPBackend, sdpa_kernel  # noqa: E402

tr.sdpa_kernel = lambda _backend: sdpa_kernel(
    [SDPBackend.FLASH_ATTENTION, SDPBackend.EFFICIENT_ATTENTION, SDPBackend.MATH])

# --- patch 3b: bound the orbit arc -------------------------------------------
# demo.py always asks for a full 360-degree preset. Overriding the primitive
# (not the preset wrapper) keeps this working across upstream revisions.
import seva.geometry as seva_geometry  # noqa: E402

_original_get_arc_horizontal_w2cs = seva_geometry.get_arc_horizontal_w2cs


def _bounded_arc_horizontal_w2cs(*a, **kw):
    kw["degree"] = args.orbit_degrees
    return _original_get_arc_horizontal_w2cs(*a, **kw)


seva_geometry.get_arc_horizontal_w2cs = _bounded_arc_horizontal_w2cs

# --- patch 3c: avoid the Windows mmap crash --------------------------------
# safetensors 0.8.0 segfaults inside torch.storage while mmapping the 3.9 GB
# CLIP checkpoint on this machine. Its `pread` backend reads the same tensors
# without mmap (and without copying the whole file into Python bytes).
import safetensors.torch as _st  # noqa: E402


def _load_file_pread(filename, device="cpu", **kwargs):
    with _st.safe_open(filename, framework="pt", device=device, backend="pread") as f:
        return f.get_tensors()


_st.load_file = _load_file_pread

# --- patch 4: VRAM residency -------------------------------------------------
os.chdir(BASE)  # demo writes to ./work_dirs
import seva.eval as ev  # noqa: E402

t_import = time.time()
import demo  # noqa: E402  (builds AE + CLIP on cuda at import)

demo.AE.cpu()
demo.CONDITIONER.cpu()
# The conditioner only ever sees the input frame(s); half precision halves both
# its host footprint and its VRAM slice during encoding.
demo.CONDITIONER.half()
torch.cuda.empty_cache()
_registry = {}


def _mem(tag: str) -> None:
    """Print host/GPU headroom so an OOM tells us which side ran out."""
    import ctypes

    class _MS(ctypes.Structure):
        _fields_ = [
            ("dwLength", ctypes.c_ulong), ("dwMemoryLoad", ctypes.c_ulong),
            ("ullTotalPhys", ctypes.c_ulonglong), ("ullAvailPhys", ctypes.c_ulonglong),
            ("ullTotalPageFile", ctypes.c_ulonglong), ("ullAvailPageFile", ctypes.c_ulonglong),
            ("ullTotalVirtual", ctypes.c_ulonglong), ("ullAvailVirtual", ctypes.c_ulonglong),
            ("ullAvailExtendedVirtual", ctypes.c_ulonglong),
        ]

    m = _MS()
    m.dwLength = ctypes.sizeof(m)
    ctypes.windll.kernel32.GlobalMemoryStatusEx(ctypes.byref(m))
    free, total = torch.cuda.mem_get_info()
    print(
        f"[mem] {tag}: host_avail={m.ullAvailPhys / 2**30:.2f}GiB "
        f"gpu_free={free / 2**30:.2f}GiB gpu_alloc={torch.cuda.memory_allocated() / 2**30:.2f}GiB",
        flush=True,
    )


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
    name = type(m).__name__
    _mem(f"before load {name}")
    if m is model:
        demo.AE.cpu()
        demo.CONDITIONER.cpu()
    elif model is not None:
        torch.nn.Module.to(model, "cpu")
    torch.cuda.empty_cache()
    torch.nn.Module.to(m, device)
    _mem(f"after load {name}")


ev.load_model = _load
ev.set_lowvram_mode(True)
_orig_unload = ev.unload_model


def _unload(m):
    torch.nn.Module.to(m, "cpu")
    torch.cuda.empty_cache()


ev.unload_model = _unload

# --- run ---------------------------------------------------------------------
work = BASE / "runs" / args.name
inp_dir = work / "input"
inp_dir.mkdir(parents=True, exist_ok=True)
scene = inp_dir / "scene.png"
shutil.copyfile(args.image, scene)

torch.cuda.reset_peak_memory_stats()
t0 = time.time()
demo.WORK_DIR = str(work / "out")
demo.main(
    data_path=str(inp_dir),
    data_items="scene.png",
    task="img2trajvid_s-prob",
    pretrained_model_name_or_path=str(WEIGHTS_DIR),
    weight_name="modelv1.1.safetensors",
    use_traj_prior=True,
    seed=args.seed,
    replace_or_include_input=True,
    traj_prior=args.traj,
    # fire would parse "4.0,2.0" into a tuple; calling main() directly does not.
    cfg=tuple(float(c) for c in args.cfg.split(",")),
    guider_types=(1, 2),
    num_targets=args.num_targets,
    L_short=args.L_short,
    T=T_VALUE,
    num_prior_frames_ratio=args.num_prior_frames_ratio,
    chunk_strategy=args.chunk_strategy,
    camera_scale=args.camera_scale,
    save_first_pass=args.save_pass_diagnostics,
    save_second_pass=args.save_pass_diagnostics,
)
report = {
    "image": str(args.image), "traj": args.traj,
    "orbit_degrees": args.orbit_degrees if args.traj == "orbit" else None,
    "num_targets": args.num_targets,
    "cfg": args.cfg, "camera_scale": args.camera_scale, "L_short": args.L_short,
    "T": args.T, "num_prior_frames_ratio": args.num_prior_frames_ratio,
    "chunk_strategy": args.chunk_strategy,
    "seed": args.seed,
    "seconds": round(time.time() - t0, 1), "load_seconds": round(t0 - t_import, 1),
    "vram_peak_gb": round(torch.cuda.max_memory_allocated() / 1e9, 2),
    "gpu": torch.cuda.get_device_name(0), "torch": torch.__version__,
}
(work / "run.json").write_text(json.dumps(report, indent=2))
print(json.dumps(report, indent=2))
print("SEVA_RUN_DONE")
