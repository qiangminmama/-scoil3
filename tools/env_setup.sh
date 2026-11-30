#!/usr/bin/env bash
# Remote payload: build the reconstruction environment on the new host.
# Ordered so the GPU stack is verified before the heavy extras run.
set -u
ROOT="${WM_ROOT:-/opt/wm}"
VENV="$ROOT/venv"
PY="$VENV/bin/python"
LOG() { printf '[%s] %s\n' "$(date +%H:%M:%S)" "$*"; }

INDEX="https://pypi.tuna.tsinghua.edu.cn/simple"
PIP="$PY -m pip install -q --index-url $INDEX --trusted-host pypi.tuna.tsinghua.edu.cn"

LOG "== env setup start on $(hostname) =="
[ -x "$PY" ] || { LOG "venv missing at $VENV (run weights_download.sh first)"; exit 1; }
"$PY" -V

LOG "== apt: colmap + build tools =="
apt-get update -q 2>&1 | tail -1
DEBIAN_FRONTEND=noninteractive apt-get install -y -q \
  colmap build-essential ninja-build ffmpeg libgl1 libglib2.0-0 2>&1 | tail -2 || true
colmap --help 2>&1 | head -1 || LOG "colmap not installed"

LOG "== torch (cu12 build from PyPI) =="
$PIP torch torchvision 2>&1 | tail -3
"$PY" - <<'EOF'
import torch
print("torch", torch.__version__, "cuda", torch.version.cuda, "available", torch.cuda.is_available())
if torch.cuda.is_available():
    print("gpu", torch.cuda.get_device_name(0), torch.cuda.get_device_capability(0))
EOF

LOG "== image / geometry / web stack =="
$PIP numpy scipy pillow scikit-image opencv-python-headless trimesh pygltflib 2>&1 | tail -2
$PIP diffusers transformers accelerate safetensors omegaconf einops 2>&1 | tail -2

LOG "== gsplat =="
$PIP gsplat 2>&1 | tail -3
"$PY" -c "import gsplat; print('gsplat', gsplat.__version__)" || LOG "gsplat import failed"
"$PY" -c "from gsplat.strategy import DefaultStrategy, MCMCStrategy; print('strategies ok')" || true

LOG "== verify =="
"$PY" - <<'EOF'
import torch, gsplat, diffusers, transformers, trimesh
print("torch", torch.__version__)
print("gsplat", gsplat.__version__)
print("diffusers", diffusers.__version__)
print("transformers", transformers.__version__)
print("trimesh", trimesh.__version__)
x = torch.zeros(1024, device="cuda")
print("cuda tensor ok", x.device)
EOF
df -h / | tail -1
echo "ENV_READY $(date -Is)" > "$ROOT/ENV_DONE"
LOG "== env setup end =="
