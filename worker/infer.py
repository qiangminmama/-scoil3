"""Executed using the server's existing TripoSR Python environment."""

import argparse
import json
import subprocess
import time
from pathlib import Path

parser = argparse.ArgumentParser()
parser.add_argument("--workspace", type=Path, required=True)
args = parser.parse_args()
workspace = args.workspace.resolve()
start = time.time()
(workspace / "output" / "0").mkdir(parents=True, exist_ok=True)
try:
    with (workspace / "inference.log").open("w") as log:
        subprocess.run(
            ["/root/miniforge3/envs/triposr/bin/python", "run.py",
             str(workspace / "input.png"), "--output-dir", str(workspace / "output"),
             "--model-save-format", "obj", "--mc-resolution", "256",
             "--pretrained-model-name-or-path", "/opt/wm-data/triposr/weights",
             "--no-remove-bg"],
            cwd="/root/triposr", stdout=log, stderr=subprocess.STDOUT, check=True,
            timeout=1800, env={**__import__("os").environ, "HF_ENDPOINT": "https://hf-mirror.com"},
        )
    obj = workspace / "output/0/mesh.obj"
    mesh = workspace / "output/0/mesh.glb"
    if not obj.is_file() or obj.stat().st_size < 100:
        raise RuntimeError("Model did not produce an OBJ")
    subprocess.run(
        ["/root/miniforge3/envs/sf/bin/python", "-c",
         "import sys, trimesh; trimesh.load(sys.argv[1], force='mesh').export(sys.argv[2])",
         str(obj), str(mesh)],
        check=True, timeout=300,
    )
    if not mesh.is_file() or mesh.stat().st_size < 100:
        raise RuntimeError("OBJ to GLB conversion failed")
    report = {
        "schemaVersion": 1, "qualityTier": "concept-preview",
        "model": "TripoSR", "execution": "remote",
        "elapsedSeconds": round(time.time() - start, 2),
        "mesh": "mesh.glb", "input": "input.png",
        "scaleCalibrated": False, "ueValidated": False,
        "collision": None, "lods": [], "status": "completed",
    }
except Exception as exc:
    report = {"status": "failed", "error": type(exc).__name__,
              "elapsedSeconds": round(time.time() - start, 2)}
(workspace / "result.json").write_text(json.dumps(report, indent=2))
if report["status"] == "failed":
    raise SystemExit(1)
