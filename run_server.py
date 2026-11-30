import os
import sys

os.environ.setdefault("SF_PUTTY_DIR", r"C:\Program Files\PuTTY")
# 场景生成只走自部署的远端 Qwen(SSH),不连任何第三方 API。
os.chdir(r"D:\AI\SpatialForge-Rebuild")
port = int(os.environ.get("SF_PORT", "8012"))
sys.argv = ["uvicorn", "app.main:app", "--host", "127.0.0.1", "--port", str(port)]
import uvicorn
uvicorn.run("app.main:app", host="127.0.0.1", port=port, log_level="info")
