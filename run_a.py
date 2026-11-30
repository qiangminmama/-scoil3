"""Linux launcher: bind on all interfaces so the browser can reach the GUI."""
import os
import sys

os.chdir("/opt/sf")
port = int(os.environ.get("SF_PORT", "18090"))
host = os.environ.get("SF_HOST", "0.0.0.0")
sys.argv = ["uvicorn", "app.main:app", "--host", host, "--port", str(port)]
import uvicorn
uvicorn.run("app.main:app", host=host, port=port, log_level="info")
