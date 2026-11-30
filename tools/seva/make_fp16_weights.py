"""Stream-convert the SEVA checkpoint to fp16 once, to cut peak VRAM in half.

`seva.utils.load_model` loads the fp32 checkpoint straight onto the GPU and only
then calls `.half()`, so a run needs 4.71 GB of VRAM just to hold the fp32 copy
before the fp16 model exists. On an 8 GB laptop GPU that alone is more than the
budget. Converting the file once, tensor by tensor, means every later run loads
2.36 GB and converts nothing.

Usage (from repo root, with the SEVA venv):
    .runtime\\seva\\venv\\Scripts\\python.exe tools\\seva\\make_fp16_weights.py
"""
from __future__ import annotations

import json
from pathlib import Path

import torch
from safetensors import safe_open
from safetensors.torch import save_file

ROOT = Path(__file__).resolve().parents[2]
BASE = ROOT / ".runtime" / "seva"
SRC = BASE / "modelv1.1.safetensors"
DST = BASE / "modelv1.1.fp16.safetensors"

# Only these dtypes benefit and are safe to narrow; integer buffers stay as-is.
NARROW = {torch.float32, torch.bfloat16, torch.float64}


def main() -> None:
    if not SRC.is_file():
        raise SystemExit(f"missing {SRC}")
    if DST.is_file() and DST.stat().st_size > 0.9 * SRC.stat().st_size / 2:
        print(f"already converted: {DST} ({DST.stat().st_size / 2**30:.2f} GiB)")
        return

    out: dict[str, torch.Tensor] = {}
    meta: dict[str, str] = {}
    with safe_open(str(SRC), framework="pt", device="cpu", backend="pread") as f:
        meta = f.metadata() or {}
        keys = list(f.keys())
        for i, key in enumerate(keys):
            t = f.get_tensor(key)
            out[key] = t.to(torch.float16) if t.dtype in NARROW else t
            if i % 100 == 0:
                print(f"  {i}/{len(keys)} {key} {tuple(t.shape)} {t.dtype}", flush=True)
    save_file(out, str(DST), metadata={**meta, "converted": "float16"})
    print(json.dumps({
        "source": str(SRC), "target": str(DST),
        "tensors": len(out),
        "source_gib": round(SRC.stat().st_size / 2**30, 2),
        "target_gib": round(DST.stat().st_size / 2**30, 2),
    }, indent=2))


if __name__ == "__main__":
    main()
