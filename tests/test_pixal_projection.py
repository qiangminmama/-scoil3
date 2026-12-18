import math
from unittest.mock import patch

import pytest

from worker import pixal_job as job


def metrics(**overrides):
    return dict(dict(iou=.88, mae_original=.20, mae_projected=.16, coverage=.11,
                     protected_pixels=120, protected_mae=.003), **overrides)


@pytest.mark.parametrize("changes, rejection", [
    ({"iou": .72}, "poor-alignment"),
    ({"coverage": 0}, "empty-projection"),
    ({"mae_projected": .199}, "insufficient-gain"),
    ({"mae_projected": math.nan}, "invalid-metrics"),
    ({"protected_mae": .04}, "face-drift"),
    ({"protected_pixels": 0}, "face-drift"),
    ({"protected_mae": None}, "face-drift"),
    ({}, None),
])
def test_projection_limits(changes, rejection):
    assert job.projection_rejection(metrics(**changes), True) == rejection


def test_object_without_face():
    assert job.projection_rejection(metrics(protected_mae=None)) is None


def test_renderer_never_publishes_unverified_atlas(tmp_path):
    (tmp_path / "mvs").mkdir()
    def run(cmd, **kwargs):
        from pathlib import Path
        from subprocess import CompletedProcess
        Path(cmd[cmd.index("--out") + 1]).write_bytes(b"unverified" * 5)
        return CompletedProcess(cmd, 0, stdout="Blender quit")
    with patch.object(job, "subject_mask", return_value=tmp_path / "mask.png"), \
         patch.object(job.subprocess, "run", run):
        result = job.project_texture(tmp_path, tmp_path / "mesh.glb", tmp_path / "img.png",
                                     tmp_path / "script.py", print)
    assert result["reason"] == "no-result"
    assert not list((tmp_path / "mvs").iterdir())


def test_container_rejects_truncation(tmp_path):
    import json
    import struct
    path = tmp_path / "mesh.glb"
    header = json.dumps({"meshes": [{}], "images": [{"bufferView": 0}]}).encode()
    header += b" " * (-len(header) % 4)
    data = (struct.pack("<4sIIII", b"glTF", 2, len(header)+32, len(header), 0x4E4F534A)
            + header + struct.pack("<II", 4, 0x004E4942) + b"1234")
    path.write_bytes(data)
    assert job.valid_projection_file(path)
    path.write_bytes(data[:-1])
    assert not job.valid_projection_file(path)
