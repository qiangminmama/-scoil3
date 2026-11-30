"""Input fidelity and exported geometry regressions; no GPU inference is simulated."""
import io
import json
from pathlib import Path
from unittest.mock import Mock, patch

import numpy as np
import pytest
import trimesh
from fastapi import UploadFile, HTTPException
from PIL import Image

from app.reference_input import prepare_reference
from app import main, runner
from app.store import Store
from worker.filter_glb_components import run
from worker.inspect_asset import inspect


def png(image):
    stream = io.BytesIO()
    image.save(stream, "PNG")
    return stream.getvalue()


def test_transparent_rgb_does_not_pollute_background():
    image = Image.new("RGBA", (512, 512), (0, 250, 0, 0))
    image.paste((255, 0, 0, 255), (150, 100, 350, 400))
    result = Image.open(io.BytesIO(prepare_reference(png(image))))
    assert result.mode == "RGB"
    assert result.getpixel((0, 0)) == (255, 255, 255)
    assert result.getpixel((result.width // 2, result.height // 2)) == (255, 0, 0)
    assert result.size == (254, 354)  # no subject cropping or aspect distortion


def test_antialiased_edges_are_composited():
    image = Image.new("RGBA", (256, 256), (255, 0, 0, 128))
    result = Image.open(io.BytesIO(prepare_reference(png(image))))
    assert result.getpixel((50, 50)) == (255, 127, 127)


def test_rgb_photo_is_not_segmented_or_cropped():
    image = Image.new("RGB", (320, 256), (10, 20, 30))
    result = Image.open(io.BytesIO(prepare_reference(png(image))))
    assert result.size == image.size
    assert result.tobytes() == image.tobytes()


def test_palette_transparency_is_respected():
    image = Image.new("P", (256, 256), 0)
    image.putpalette([0, 255, 0, 255, 0, 0] + [0] * 762)
    image.info["transparency"] = 0
    image.paste(1, (40, 40, 200, 200))
    result = Image.open(io.BytesIO(prepare_reference(png(image))))
    assert result.getpixel((0, 0)) == (255, 255, 255)


@pytest.mark.parametrize("image", [Image.new("RGBA", (256, 256)), Image.new("RGB", (200, 256))])
def test_invalid_reference_is_rejected(image):
    with pytest.raises(ValueError):
        prepare_reference(png(image))


def test_preserve_small_disconnected_part_and_embedded_texture(tmp_path):
    body = trimesh.creation.icosphere(subdivisions=2)
    detail = trimesh.creation.box(extents=(0.1, 0.1, 0.1))
    detail.apply_translation((1.2, 0, 0))
    mesh = trimesh.util.concatenate([body, detail])
    mesh.visual = trimesh.visual.texture.TextureVisuals(
        uv=np.zeros((len(mesh.vertices), 2)), image=Image.new("RGB", (8, 8), "red"))
    source, output = tmp_path / "source.glb", tmp_path / "mesh.glb"
    mesh.export(source)
    result = run(source, output, tmp_path / "report.json", preserve_components=True)
    assert result["componentCountAfter"] == 2
    assert result["removedFaces"] == 0
    audit = inspect(output)
    assert audit["triangles"] == len(mesh.faces)
    assert audit["embeddedTextures"] == 1
    assert audit["uvTriangles"] == len(mesh.faces)


def test_seva_rebuild_uses_image_not_nonexistent_archive(tmp_path):
    store = Store(tmp_path)
    source = store.submit("seva-mvs-v1:test-image")
    store.claim()
    store.finish(source["id"], error="old launch failed")
    (tmp_path / "inputs").mkdir()
    (tmp_path / "inputs/test-image.png").write_bytes(png(Image.new("RGB", (256, 256))))
    with patch.object(main, "ROOT", tmp_path), patch.object(main, "store", store):
        rebuilt = main.rebuild(source["id"])
    assert rebuilt["parent_job_id"] == source["id"]
    assert rebuilt["status"] == "queued"


def test_new_reference_does_not_reuse_legacy_failed_job(tmp_path):
    import hashlib
    raw = png(Image.new("RGB", (256, 256), "red"))
    store = Store(tmp_path)
    old = store.submit("seva-mvs-v1:" + hashlib.sha256(raw).hexdigest(), client_id="test")
    worker = dict(online=True, seva=True, mvs=True, host="ip.fz8.suanlix.cn", port=17348)
    with patch.object(main, "ROOT", tmp_path), patch.object(main, "store", store), \
         patch.object(main, "queue_worker_status", return_value=worker), \
         patch.object(main.local_reconstruction, "enabled", return_value=False), \
         patch.object(main, "billing_client", return_value="test"), patch.object(main, "billing"):
        new = main._submit_seva(Mock(), UploadFile(filename="reference.png", file=io.BytesIO(raw)))
    assert new["id"] != old["id"]
    assert (tmp_path / "inputs" / (new["request_key"].split(":")[1] + ".png")).is_file()


@pytest.mark.parametrize("kind", ["seva-mvs-v1", "seva-views-v1"])
def test_generated_launch_script_is_valid_bash_and_preserves_details(tmp_path, kind):
    import shlex
    import shutil
    import subprocess
    bash = shutil.which("bash")
    git_bash = Path("C:/Program Files/Git/bin/bash.exe")
    if git_bash.is_file():
        bash = str(git_bash)
    if not bash:
        pytest.skip("bash required to validate remote launch syntax")
    (tmp_path / "inputs").mkdir()
    (tmp_path / "inputs/test.png").write_bytes(png(Image.new("RGB", (256, 256))))
    remote = Mock(host="ip.fz8.suanlix.cn", port=17348)
    with patch.object(runner, "ROOT", tmp_path), patch.object(runner, "store"), \
         patch.object(runner, "monitor"), patch.object(runner, "render_budget", return_value=[]):
        runner.execute(dict(id="syntax-check", request_key=f"{kind}:test"), remote)
    launch = remote.command.call_args.args[0]
    command = shlex.split(launch)[3]
    script = shlex.split(command)[-1]
    checked = subprocess.run([bash, "-n"], input=script, text=True, capture_output=True)
    assert checked.returncode == 0, checked.stderr
    assert '"completeObject":False' in script
    if kind == "seva-mvs-v1":
        assert "SF_SINGLE_COMPONENT=0 SF_PRESERVE_COMPONENTS=1" in script
