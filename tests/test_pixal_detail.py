import json
from pathlib import Path
from subprocess import CompletedProcess
from unittest.mock import patch

import numpy as np
import trimesh
from PIL import Image
from worker import pixal_job as job
from worker.filter_glb_components import run, valid_surface_faces


def test_collapse_and_same_winding_only():
    points = [(0,0,0), (1,0,0), (2,0,0), (0,1e-8,0)]
    keep, collapsed, dup = valid_surface_faces(points, [(0,1,2),(0,1,3),(3,0,1),(0,3,1)])
    assert keep == [(0,1,3),(0,3,1)] and collapsed == dup == 1


def test_preserve_near_detail_and_clean_far_debris(tmp_path):
    mesh = trimesh.creation.icosphere(subdivisions=2)
    tip = trimesh.creation.box(extents=(.03,.03,.2))
    near = tip.copy().apply_translation((1.05,0,0))
    far = tip.copy().apply_translation((3,0,0))
    src = tmp_path/"src.glb"
    dest = tmp_path/"mesh.glb"
    trimesh.util.concatenate([mesh, near, far]).export(src)
    report = run(src,dest,tmp_path/"audit.json",preserve_components=True,remove_floating=True)
    assert report["componentCountBefore"] == 3
    assert report["componentCountAfter"] == 2
    assert report["removedFaces"] == len(far.faces)
    assert len(trimesh.load(dest, force="mesh").faces) == len(mesh.faces)+len(near.faces)


def test_manual_views_follow_ui_order():
    graph = json.loads(Path("worker/pixal3d_mv_api.json").read_text())
    for name, crop in zip(("front","right","back","left"),job.MODES["multiview"]["crops"]):
        save = graph["324"]["inputs"][name][0]
        mask = graph[save]["inputs"]["images"][0]
        assert graph[mask]["inputs"]["images"][0] == crop


def test_seva_retains_actual_front(tmp_path):
    source = tmp_path/"front.png"
    Image.new("RGB",(256,256),"red").save(source)
    def generate(command, **kwargs):
        assert command[command.index("--num_targets")+1] == "3"
        root = tmp_path/command[command.index("--name")+1]/"out/demo/scene/samples-rgb"
        root.mkdir(parents=True)
        for i,color in enumerate(["black","blue","white","yellow"]):
            Image.new("RGB",(256,256),color).save(root/f"{i}.png")
        return CompletedProcess(command,0,stdout="")
    with patch.object(job,"SEVA_RUNS",str(tmp_path)),patch.object(job.subprocess,"run",generate):
        with Image.open(job.seva_turnaround(source,tmp_path,print)) as sheet:
            assert sheet.size == (4096,1024)
            assert sheet.getpixel((512,512)) == (255,0,0)
            assert sheet.getpixel((1536,512)) == (0,0,255)


def test_smart_fallback(tmp_path):
    def bake(command,**kwargs):
        if "--detail" in command:
            return CompletedProcess(command,1,stdout="error")
        Path(command[command.index("--output")+1]).write_bytes(b"mock")
        return CompletedProcess(command,0,stdout='SMART_RESULT {"faces": 12000}')
    with patch.object(job.subprocess,"run",bake),patch.object(job,"valid_projection_file",return_value=True):
        assert job.smart_asset(tmp_path,tmp_path/"mesh.glb","worker.py","high",print)["faces"] == 12000
    assert (tmp_path/"smart.glb").is_file()
