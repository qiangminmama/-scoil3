"""Localize where the Windows SEVA runtime dies (access violation on import/load).

Prints a marker before every heavy step and flushes, so a hard crash still shows
the last step that completed. Run with the SEVA venv:

    .runtime\\seva\\venv\\Scripts\\python.exe tools\\seva\\diag_local_import.py
"""
from __future__ import annotations

import os
import sys
import types
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
BASE = ROOT / ".runtime" / "seva"
SRC = BASE / "src" / "stable-virtual-camera"
os.environ.setdefault("HF_HOME", str(BASE / "hf"))
os.environ.setdefault("PYTORCH_CUDA_ALLOC_CONF", "expandable_segments:True")


def step(name):
    print(f"[step] {name}", flush=True)


step("torch import")
import torch

step(f"torch {torch.__version__} cuda={torch.cuda.is_available()}")
if torch.cuda.is_available():
    free, total = torch.cuda.mem_get_info()
    step(f"gpu={torch.cuda.get_device_name(0)} free={free/2**30:.2f}GB total={total/2**30:.2f}GB")

step("gradio stub")
if "gradio" not in sys.modules:
    try:
        import gradio  # noqa: F401
    except ImportError:
        _gr = types.ModuleType("gradio")
        _gr.Progress = type("Progress", (), {})
        sys.modules["gradio"] = _gr

step("sys.path insert")
sys.path.insert(0, str(SRC))

step("import diffusers.models")
import diffusers.models  # noqa: E402

step("import open_clip")
import open_clip  # noqa: E402

step("import seva.modules.transformer")
import seva.modules.transformer  # noqa: E402

step("import seva.eval")
import seva.eval  # noqa: E402

step("chdir base")
os.chdir(BASE)

step("import demo (loads weights on cpu)")
import demo  # noqa: E402

step("demo imported; moving AE/CONDITIONER to cpu")
demo.AE.cpu()
demo.CONDITIONER.cpu()
torch.cuda.empty_cache()

step("done")
