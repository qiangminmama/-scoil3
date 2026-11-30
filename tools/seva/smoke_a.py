"""Pre-CLIP smoke test on A: seva imports, VAE from local dir, denoiser weights load in fp16."""
import sys
import time
import types

sys.path.insert(0, "/opt/wm/src/stable-virtual-camera")
_gr = types.ModuleType("gradio")
_gr.Progress = type("Progress", (), {})
sys.modules.setdefault("gradio", _gr)

import torch  # noqa: E402

t = time.time()
import seva.eval  # noqa: E402,F401
import seva.sampling  # noqa: E402,F401
from seva.model import SGMWrapper  # noqa: E402,F401
from seva.utils import load_model  # noqa: E402
from diffusers.models import AutoencoderKL  # noqa: E402

print("imports ok", round(time.time() - t, 1), "s")
vae = AutoencoderKL.from_pretrained("/opt/wm/weights/seva/sd21-vae", subfolder="vae", use_safetensors=True)
print("vae ok", sum(p.numel() for p in vae.parameters()) / 1e6, "M params")
m = load_model(model_version=1.1, pretrained_model_name_or_path="/opt/wm/weights/seva",
               weight_name="modelv1.1.safetensors", device="cpu", verbose=True)
print("denoiser ok", round(sum(p.numel() for p in m.parameters()) / 1e9, 3), "B params")
m = m.half().cuda()
print("cuda alloc", round(torch.cuda.memory_allocated() / 1e9, 2), "GB on", torch.cuda.get_device_name(0))
print("SMOKE_OK")
