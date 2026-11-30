"""Read-only probe of GPU host A before installing Stable Virtual Camera.

Usage: python tools/seva/a_probe.py   (reads SF_REMOTE_* from .env)
"""
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT))

from dotenv import load_dotenv  # noqa: E402

load_dotenv(ROOT / ".env")

from app.remote import Remote, RemoteError  # noqa: E402

PROBE = r"""
echo '== host'; hostname; uptime
echo '== gpu'; nvidia-smi --query-gpu=name,memory.total,memory.used,utilization.gpu --format=csv,noheader 2>&1
echo '== gpu procs'; nvidia-smi --query-compute-apps=pid,process_name,used_memory --format=csv,noheader 2>&1
echo '== disk'; df -h / /opt /root 2>/dev/null
echo '== venv'; /opt/wm/venv/bin/python -c "import torch,sys;print(sys.version.split()[0],torch.__version__,torch.cuda.is_available())" 2>&1
/opt/wm/venv/bin/python -c "import flash_attn;print('flash_attn',flash_attn.__version__)" 2>&1 | tail -1
/opt/wm/venv/bin/python -c "import diffusers,transformers;print('diffusers',diffusers.__version__,'transformers',transformers.__version__)" 2>&1 | tail -1
echo '== weights'; du -sh /opt/wm/weights/* 2>/dev/null
echo '== seva'; ls -d /opt/wm/src/stable-virtual-camera /opt/wm/weights/seva* 2>&1
echo '== hf'; ls ~/.cache/huggingface/token 2>&1; du -sh ~/.cache/huggingface 2>/dev/null
echo '== net'; timeout 8 curl -sI https://hf-mirror.com | head -1; timeout 8 curl -sI https://github.com | head -1
echo '== big dirs'; timeout 60 du -xsh /opt/wm/* /root/* 2>/dev/null | sort -rh | head -20
echo PROBE_DONE
"""

try:
    remote = Remote()
    print("connecting", remote.host, remote.port, flush=True)
    remote.check_available(timeout=20)
    print("ssh ok", flush=True)
    print(remote.command(PROBE, timeout=180, attempts=1), flush=True)
except RemoteError as exc:
    print("REMOTE_ERROR:", exc)
    sys.exit(2)
