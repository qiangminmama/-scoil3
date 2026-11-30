import hashlib
import json
import os
import shlex
from pathlib import Path

from app.remote import Remote
from industrial_cad.models import BracketParameters, CadManifest
from industrial_cad.sketch_models import SketchDocument


REMOTE_ROOT = os.environ.get(
    "SF_REMOTE_CAD_ROOT", "/root/spatialforge-rebuild/cad-jobs"
)
REMOTE_PYTHON = os.environ.get(
    "SF_REMOTE_CAD_PYTHON", "/root/spatialforge-rebuild/cad-env/bin/python"
)
WORKER = Path(__file__).resolve().parents[1] / "worker" / "generate_bracket.py"
SKETCH_WORKER = Path(__file__).resolve().parents[1] / "worker" / "generate_sketch_cad.py"


def design_id(parameters: BracketParameters) -> str:
    payload = json.dumps(
        parameters.model_dump(), sort_keys=True, separators=(",", ":")
    ).encode()
    return hashlib.sha256(payload).hexdigest()[:24]


def generate_bracket(parameters: BracketParameters) -> CadManifest:
    remote = Remote()
    job_id = design_id(parameters)
    workspace = f"{REMOTE_ROOT}/{job_id}"
    worker_path = f"{REMOTE_ROOT}/generate_bracket.py"
    input_path = f"{workspace}/parameters.json"
    manifest_path = f"{workspace}/manifest.json"

    remote.command(f"mkdir -p {shlex.quote(workspace)}")
    remote.upload(WORKER, worker_path)

    local_input = (
        Path(os.environ.get("SF_DATA_DIR", Path(__file__).resolve().parents[1] / "data"))
        / "industrial-inputs"
        / f"{job_id}.json"
    )
    local_input.parent.mkdir(parents=True, exist_ok=True)
    local_input.write_text(parameters.model_dump_json(indent=2), encoding="utf-8")
    remote.upload(local_input, input_path)
    remote.command(
        f"{shlex.quote(REMOTE_PYTHON)} {shlex.quote(worker_path)} "
        f"{shlex.quote(input_path)} {shlex.quote(workspace)}",
        timeout=300,
    )
    raw = remote.command(f"cat {shlex.quote(manifest_path)}")
    return CadManifest.model_validate_json(raw)


def generate_sketch_document(document: SketchDocument) -> CadManifest:
    payload = document.model_dump_json()
    job_id = hashlib.sha256(payload.encode()).hexdigest()[:24]
    workspace = f"{REMOTE_ROOT}/{job_id}"
    worker_path = f"{REMOTE_ROOT}/generate_sketch_cad.py"
    input_path = f"{workspace}/document.json"
    manifest_path = f"{workspace}/manifest.json"
    remote = Remote()
    remote.command(f"mkdir -p {shlex.quote(workspace)}")
    remote.upload(SKETCH_WORKER, worker_path)

    local_input = (
        Path(os.environ.get("SF_DATA_DIR", Path(__file__).resolve().parents[1] / "data"))
        / "sketch-inputs"
        / f"{job_id}.json"
    )
    local_input.parent.mkdir(parents=True, exist_ok=True)
    local_input.write_text(payload, encoding="utf-8")
    remote.upload(local_input, input_path)
    remote.command(
        f"{shlex.quote(REMOTE_PYTHON)} {shlex.quote(worker_path)} "
        f"{shlex.quote(input_path)} {shlex.quote(workspace)}",
        timeout=300,
    )
    return CadManifest.model_validate_json(
        remote.command(f"cat {shlex.quote(manifest_path)}")
    )


def remote_file(design_id_value: str, filename: str) -> tuple[Remote, str, int]:
    allowed = {"model.step", "drawing.dxf", "preview.stl", "manifest.json"}
    if filename not in allowed:
        raise FileNotFoundError(filename)
    if (
        len(design_id_value) != 24
        or any(char not in "0123456789abcdef" for char in design_id_value)
    ):
        raise FileNotFoundError(design_id_value)
    remote = Remote()
    path = f"{REMOTE_ROOT}/{design_id_value}/{filename}"
    return remote, path, remote.file_size(path)

