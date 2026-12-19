"""Run one Pixal3D job on the GPU host and prepare web-ready deliverables."""

from __future__ import annotations

import argparse
import asyncio
import json
import math
import os
import pathlib
import shutil
import struct
import subprocess
import sys
import threading
import time
import urllib.parse
import urllib.request
import uuid

from PIL import Image

COMFY = "http://127.0.0.1:8188"
COMFY_WS = "ws://127.0.0.1:8188/ws"
COMFY_ROOT = pathlib.Path("/opt/wm-data/comfy")
COMFY_INPUT = COMFY_ROOT / "input"
COMFY_OUTPUT = COMFY_ROOT / "output"
PY = "/root/miniforge3/envs/sf/bin/python"

# Stable Virtual Camera (single image -> orbit views) used by the auto mode.
SEVA_PY = os.environ.get("SF_SEVA_PYTHON", "/opt/wm/venv/bin/python")
SEVA_HOME = os.environ.get("SF_SEVA_HOME", "/opt/wm/seva")
SEVA_RUNNER = os.environ.get("SF_SEVA_RUNNER", "run_a.py")
SEVA_RUNS = os.environ.get("SF_SEVA_ROOT", "/opt/wm/seva/runs")

# Texture re-projection (single-image jobs): Blender fits the input camera,
# renders a UV pass and blends the photo into the base colour texture.
BLENDER = os.environ.get("SF_BLENDER", "/opt/wm-data/blender-4.2.3-linux-x64/blender")
PROJECT_TEXTURE = os.environ.get("SF_PROJECT_TEXTURE", "1") != "0"
# face: only re-project the detected face box (keeps the body's own bake);
# full: the whole visible subject.
PROJECT_SCOPE = os.environ.get("SF_PROJECT_SCOPE", "full")
FACE_PY = os.environ.get("SF_FACE_PYTHON", "/opt/wm-data/face2-venv/bin/python")
SEVA_TARGETS = 3  # endpoint=False, plus the reference gives 0/90/180/270
SEVA_STEPS = os.environ.get("SF_SEVA_STEPS", "12")

# Graph-specific node ids. Multi-view takes a 1×4 turnaround sheet: the four
# ImageCropV2 nodes slice it into equal columns before background removal.
MODES = {
    "single": {"input": "122", "save": "322", "crops": ()},
    # Upload convention is front/right/back/left, the graph expects front/left/back/right.
    "multiview": {"input": "364", "save": "372", "crops": ("338", "345", "342", "341")},
    # auto: single photo -> SEVA 1×4 sheet -> the same multiview graph
    "auto": {"input": "364", "save": "372", "crops": ("338", "341", "342", "345")},
}

QUALITY = {
    "fast": {
        "steps": {"3": 8, "18": 12, "23": 8, "12": 8},
        "decimate": 250_000,
        "texture": 2048,
        "normal": 2048,
        "remesh": 640,
        "ao": 1024,
        "upsample": 1024,
    },
    "standard": {
        "steps": {"3": 16, "18": 28, "23": 16, "12": 20},
        "decimate": 1_500_000,
        "texture": 8192,
        "normal": 4096,
        "remesh": 1024,
        "ao": 4096,
        "upsample": 1536,
    },
    "high": {
        # Maxed voxel resolution (2048, node limit) + 24 texture steps + 2M
        # faces: verified on RTX 3080 10GB in ~21 min (no OOM).
        "steps": {"3": 16, "18": 28, "23": 16, "12": 24},
        "decimate": 2_000_000,
        "texture": 8192,
        "normal": 4096,
        "remesh": 1024,
        "ao": 4096,
        "upsample": 2048,
    },
}

# Texel gap between UV charts. With padding=1 the bake's gutter fill only covers
# one texel, so any mip level that straddles a chart border blends two unrelated
# charts: at 2048 that painted dark lines along every fold (the 8192 master
# looked clean only because each chart was 4x wider in texels). 16 is the node
# maximum and leaves a corridor wide enough for a 4x mip step.
UNWRAP_PADDING = int(os.environ.get("SF_UNWRAP_PADDING", "16"))

# Remesh exists to clean topology, not to smooth the model. The old
# smooth_iters=20 erased folds/creases, and because the normal map is baked from
# that same over-smoothed mesh it came out ~90% flat ("法线不够"). Snap the
# dual-contoured vertices back onto the generated surface and keep smoothing
# light so the normal bake has real detail to transfer.
REMESH_SMOOTH = int(os.environ.get("SF_REMESH_SMOOTH", "3"))
PROJECT_BACK = float(os.environ.get("SF_PROJECT_BACK", "1.0"))
REMESH_BAND = float(os.environ.get("SF_REMESH_BAND", "1.0"))
NORMAL_CAGE = float(os.environ.get("SF_NORMAL_CAGE", "0.05"))
# Where the AO bake reads occlusion from: the remeshed surface (241) is plenty
# for broad occlusion and much cheaper than the decoded shape.
BAKE_HIGH_POLY = os.environ.get("SF_BAKE_HIGH_POLY", "241")
# Normal-map high-poly source. The decoded shape (92) keeps the real micro
# detail (~14.7M faces); the voxel remesh (241) smooths it away, so baking
# remesh->decimate gave soft, flat normals. Baking directly from 92 at 4096
# OOMs on the 10GB card, so an intermediate DecimateMesh output (186n) keeps
# the raw surface at a face budget that fits while carrying far more detail.
NORMAL_HIGH_POLY_FACES = int(os.environ.get("SF_NORMAL_HIGH_POLY_FACES", "4000000"))
# High tier runs after FreeVramJoin has released model VRAM, so it can keep a
# larger slice of the decoded shape for the 4096 normal bake.
HIGH_NORMAL_HIGH_POLY_FACES = int(os.environ.get("SF_HIGH_NORMAL_HIGH_POLY_FACES", "8000000"))
# Fine-tuned texture/normal super-resolution models on the GPU host.
SR_ENHANCE = os.environ.get("SF_SR_ENHANCE", "1") != "0"
SR_BASE_MODEL = os.environ.get("SF_SR_BASE_MODEL", "/opt/wm-data/sr/models/base_x4_finetune.pth")
SR_NORMAL_MODEL = os.environ.get("SF_SR_NORMAL_MODEL", "/opt/wm-data/sr/models/normal_x4_finetune.pth")
# Smart Mesh: QuadriFlow quad retopology with automatic UV and baked maps.
SMART_MESH = os.environ.get("SF_SMART_MESH", "1") != "0"
SMART_FACES = int(os.environ.get("SF_SMART_FACES", "12000"))
SMART_TEXTURE = int(os.environ.get("SF_SMART_TEXTURE", "2048"))

# ComfyUI node class -> label shown in the job page. The graph runs the shape
# stage, two diffusion samplers, the texture stage, then remesh/UV/bake.
NODE_LABELS = {
    "LoadImage": "载入图片",
    "RemoveBackground": "主体抠图",
    "ImageCropToMask": "主体裁剪",
    "LoadMoGeModel": "载入相机模型",
    "MoGeInference": "估计相机视野",
    "MoGeGeometryToFOV": "换算视野",
    "Pixal3DConditioning": "图像条件编码",
    "Pixal3DMultiViewConditioning": "多视图条件编码",
    "ImageCropV2": "视图裁剪",
    "Trellis2ShapeStage": "形状生成",
    "Trellis2UpsampleStage": "形状上采样",
    "Trellis2TextureStage": "贴图生成",
    "KSampler": "扩散采样",
    "VaeDecodeShapeTrellis": "解码形状",
    "VaeDecodeStructureTrellis2": "解码结构",
    "VaeDecodeTextureTrellis": "解码贴图",
    "RemeshMesh": "网格重建",
    "MeshSmoothNormals": "法线平滑",
    "DecimateMesh": "面数精简",
    "UnwrapMesh": "UV 展开",
    "BakeTextureFromVoxel": "烘焙颜色",
    "BakeNormalMapFromMesh": "烘焙法线",
    "BakeAmbientOcclusion": "烘焙 AO",
    "ApplyTextureToMesh": "合成 PBR 贴图",
    "MeshToFile3D": "导出网格",
    "GetMeshInfo": "网格检查",
    "Save3DAdvanced": "保存 GLB",
}


class Log:
    """Line log shared by stdout and the file the runner tails each poll."""

    def __init__(self, path: str | None):
        self.file = open(path, "a", encoding="utf-8", buffering=1) if path else None

    def __call__(self, message: str) -> None:
        line = f"{time.strftime('%H:%M:%S')} {message}"
        print(line, flush=True)
        if self.file:
            self.file.write(line + "\n")


def apply_quality_spec(tier: str, spec_file: str) -> None:
    """Merge admin-configured parameters for this tier over the built-in budget."""
    try:
        data = json.loads(pathlib.Path(spec_file).read_text(encoding="utf-8"))
    except (OSError, ValueError):
        return
    if not isinstance(data, dict) or tier not in QUALITY:
        return
    base = json.loads(json.dumps(QUALITY[tier]))
    for key, low, high in (
        ("decimate", 20_000, 2_000_000),
        ("texture", 256, 16384),
        ("normal", 256, 16384),
        ("remesh", 256, 2048),
        ("ao", 256, 16384),
        ("upsample", 1024, 2048),
    ):
        value = data.get(key)
        if isinstance(value, int) and low <= value <= high:
            base[key] = value
    steps = data.get("steps")
    if isinstance(steps, dict):
        for node in base["steps"]:
            value = steps.get(node)
            if isinstance(value, int) and 1 <= value <= 64:
                base["steps"][node] = value
    QUALITY[tier] = base


def apply_quality(prompt: dict, quality: str) -> dict:
    spec = QUALITY[quality]
    for node_id, steps in spec["steps"].items():
        if node_id in prompt:
            prompt[node_id]["inputs"]["steps"] = steps
    if "186" in prompt:
        prompt["186"]["inputs"]["target_face_count"] = spec["decimate"]
    if "288" in prompt:
        prompt["288"]["inputs"]["value"] = spec["texture"]
    if "224" in prompt:
        prompt["224"]["inputs"]["resolution"] = spec["normal"]
        prompt["224"]["inputs"]["cage_distance"] = NORMAL_CAGE
        normal_faces = HIGH_NORMAL_HIGH_POLY_FACES if quality == "high" else NORMAL_HIGH_POLY_FACES
        if "92" in prompt and normal_faces > 0:
            mesh_src = (["free_join", 0] if "free_join" in prompt else
                        ["free_shape", 0] if "free_shape" in prompt else ["92", 0])
            prompt["186n"] = {
                "class_type": "DecimateMesh",
                "inputs": {
                    "mesh": mesh_src,
                    "target_face_count": normal_faces,
                    "placement_mode": "midpoint",
                },
            }
            prompt["224"]["inputs"]["high_poly"] = ["186n", 0]
        else:
            prompt["224"]["inputs"]["high_poly"] = [BAKE_HIGH_POLY, 0]
    if "241" in prompt:
        inputs = prompt["241"]["inputs"]
        inputs["resolution"] = spec["remesh"]
        inputs["smooth_iters"] = REMESH_SMOOTH
        inputs["project_back"] = PROJECT_BACK
        inputs["band"] = REMESH_BAND
        if quality == "high":
            # Preserve narrow accessories until the distance-aware cleanup.
            inputs["drop_small_components"] = 0.001
            inputs["smooth_iters"] = min(2, REMESH_SMOOTH)
    if "233" in prompt:
        prompt["233"]["inputs"]["resolution"] = spec["ao"]
        prompt["233"]["inputs"]["high_poly"] = [BAKE_HIGH_POLY, 0]
    if "196" in prompt:
        prompt["196"]["inputs"]["padding"] = UNWRAP_PADDING
    if "94" in prompt:
        prompt["94"]["inputs"]["target_resolution"] = spec["upsample"]
    return prompt


def post(prompt: dict, client_id: str) -> str:
    payload = json.dumps({"prompt": prompt, "client_id": client_id}).encode()
    request = urllib.request.Request(f"{COMFY}/api/prompt", data=payload,
                                     headers={"Content-Type": "application/json"})
    with urllib.request.urlopen(request, timeout=60) as response:
        body = json.loads(response.read())
    if "prompt_id" not in body:
        raise RuntimeError(f"ComfyUI rejected the prompt: {json.dumps(body)[:800]}")
    return body["prompt_id"]


def queue_position(prompt_id: str) -> int | None:
    """0 means running now, n means n jobs ahead; None when not queued."""
    try:
        with urllib.request.urlopen(f"{COMFY}/queue", timeout=10) as response:
            queue = json.loads(response.read())
    except Exception:
        return None
    running = queue.get("queue_running") or []
    if any(item[1] == prompt_id for item in running if len(item) > 1):
        return 0
    for index, item in enumerate(queue.get("queue_pending") or []):
        if len(item) > 1 and item[1] == prompt_id:
            return index + 1
    return None


def free_comfy(log) -> None:
    """Ask ComfyUI to drop its loaded models.

    SEVA peaks around 8 GB and the 3080 has 10 GB; ComfyUI keeps ~3 GB resident
    after a generation. /free only unloads weights — the service keeps running
    and reloads on the next prompt.
    """
    payload = json.dumps({"unload_models": True, "free_memory": True}).encode()
    request = urllib.request.Request(
        f"{COMFY}/free", data=payload, headers={"Content-Type": "application/json"}
    )
    try:
        with urllib.request.urlopen(request, timeout=60) as response:
            response.read()
        log("comfyui: models unloaded to make room for SEVA")
    except Exception as exc:
        log(f"comfyui: /free failed ({exc}); continuing")


def seva_turnaround(image: pathlib.Path, workspace: pathlib.Path, log) -> pathlib.Path:
    """One photo -> orbit views -> a 1×4 turnaround sheet for the multiview graph."""
    # SEVA's memory scales with frame area, and it only takes the short side as
    # a knob (>=576). Very tall/narrow photos blow past 9 GB once padded to the
    # model's frame, so clamp the aspect to 3:4…7:5 on a white canvas first.
    prepared = workspace / "seva-input.png"
    seva_input = image
    with Image.open(image) as source:
        source = source.convert("RGB")
        width, height = source.size
        ratio = width / height
        target = min(max(ratio, 0.75), 1.4)
        if abs(target - ratio) > 0.01:
            if ratio < target:
                canvas = Image.new("RGB", (round(height * target), height), (255, 255, 255))
                canvas.paste(source, ((canvas.width - width) // 2, 0))
            else:
                canvas = Image.new("RGB", (width, round(width / target)), (255, 255, 255))
                canvas.paste(source, (0, (canvas.height - height) // 2))
            canvas.save(prepared)
            seva_input = prepared
            log(f"seva: padded {width}x{height} -> {canvas.width}x{canvas.height}")

    run_name = f"pixal-{uuid.uuid4().hex[:8]}"
    command = [
        SEVA_PY, SEVA_RUNNER,
        "--image", str(seva_input),
        "--name", run_name,
        "--num_targets", str(SEVA_TARGETS),
        "--orbit_degrees", "360", "--orbit_direction", "cw",
        "--L_short", "576",
        "--num_steps", SEVA_STEPS,
    ]
    log("seva: " + " ".join(command))
    completed = subprocess.run(
        command, cwd=SEVA_HOME, stdout=subprocess.PIPE, stderr=subprocess.STDOUT,
        text=True, timeout=1800,
    )
    tail = " / ".join(completed.stdout.splitlines()[-3:])
    log(f"seva: exit {completed.returncode} {tail}")
    if completed.returncode != 0:
        raise RuntimeError(f"SEVA view generation failed (exit {completed.returncode})")
    frames = sorted(pathlib.Path(SEVA_RUNS).glob(f"{run_name}/out/*/scene/samples-rgb/*.png"))
    if len(frames) != SEVA_TARGETS + 1:
        raise RuntimeError(f"SEVA returned {len(frames)} frames, expected one reference and three views")
    # Restore the actual reference instead of an autoencoder reconstruction.
    picks = [seva_input, *frames[1:]]
    tiles = []
    with Image.open(frames[1]) as reference:
        width = max(1, round(reference.width * 1024 / reference.height))
    for frame in picks:
        with Image.open(frame) as view:
            view = view.convert("RGB")
            from PIL import ImageOps
            tiles.append(ImageOps.pad(view, (width, 1024), method=Image.LANCZOS, color="white"))
    sheet = Image.new("RGB", (sum(tile.width for tile in tiles), 1024), (255, 255, 255))
    left = 0
    for tile in tiles:
        sheet.paste(tile, (left, 0))
        left += tile.width
    target = workspace / "sheet.png"
    sheet.save(target)
    log(f"seva: sheet {sheet.width}x{sheet.height} from {len(frames)} frames")
    return target


def subject_mask(image: pathlib.Path, workspace: pathlib.Path, log) -> pathlib.Path | None:
    """BiRefNet cutout of the input photo, via the local ComfyUI instance."""
    staged = COMFY_INPUT / f"pixmask-{uuid.uuid4().hex[:8]}{image.suffix}"
    shutil.copy(image, staged)
    prompt = {
        "1": {"class_type": "LoadImage", "inputs": {"image": staged.name}},
        "2": {"class_type": "LoadBackgroundRemovalModel",
              "inputs": {"bg_removal_name": "birefnet.safetensors"}},
        "3": {"class_type": "RemoveBackground",
              "inputs": {"image": ["1", 0], "bg_removal_model": ["2", 0]}},
        "4": {"class_type": "MaskPreview", "inputs": {"mask": ["3", 0]}},
    }
    payload = json.dumps({"prompt": prompt, "client_id": uuid.uuid4().hex}).encode()
    request = urllib.request.Request(f"{COMFY}/prompt", data=payload,
                                     headers={"Content-Type": "application/json"})
    try:
        prompt_id = json.loads(urllib.request.urlopen(request, timeout=60).read())["prompt_id"]
    except Exception as exc:
        log(f"mask: prompt rejected ({exc})")
        return None
    deadline = time.time() + 300
    while time.time() < deadline:
        time.sleep(2)
        try:
            history = json.loads(urllib.request.urlopen(f"{COMFY}/history/{prompt_id}", timeout=30).read())
        except Exception:
            continue
        entry = history.get(prompt_id)
        if not entry:
            continue
        status = entry.get("status", {})
        if status.get("status_str") == "error":
            log(f"mask: comfy error {json.dumps(status)[:200]}")
            return None
        if not status.get("completed"):
            continue
        found = None
        for node in entry.get("outputs", {}).values():
            for item in node.get("images") or []:
                found = item
        if found is None:
            return None
        query = urllib.parse.urlencode({
            "filename": found["filename"],
            "subfolder": found.get("subfolder", ""),
            "type": found.get("type", "temp"),
        })
        target = workspace / "mask.png"
        try:
            with urllib.request.urlopen(f"{COMFY}/view?{query}", timeout=60) as response:
                target.write_bytes(response.read())
        except Exception as exc:
            log(f"mask: download failed ({exc})")
            return None
        log(f"mask: {target.stat().st_size} bytes")
        return target
    log("mask: timeout")
    return None


def face_mask(mask_path: pathlib.Path, image: pathlib.Path, workspace: pathlib.Path,
              script: pathlib.Path, log) -> pathlib.Path | None:
    """Restrict a subject mask to the detected face (with margin)."""
    try:
        completed = subprocess.run([FACE_PY, str(script), str(image)],
                                   stdout=subprocess.PIPE, stderr=subprocess.DEVNULL,
                                   text=True, timeout=180)
        box = json.loads(completed.stdout.strip() or "null")
    except Exception as exc:
        log(f"face: detection failed ({exc})")
        return None
    if not box or box.get("w", 0) < 48 or box.get("h", 0) < 48:
        log("face: no usable detection")
        return None
    with Image.open(mask_path) as source:
        mask = source.convert("L")
        width, height = mask.size
        x, y, w, h = box["x"], box["y"], box["w"], box["h"]
        pad = 0.35
        box_left = max(0, int(x - w * pad))
        box_top = max(0, int(y - h * pad))
        box_right = min(width, int(x + w * (1 + pad)))
        box_bottom = min(height, int(y + h * (1 + pad)))
        cropped = mask.crop((box_left, box_top, box_right, box_bottom))
        face = Image.new("L", (width, height), 0)
        face.paste(cropped, (box_left, box_top))
    target = workspace / "mask-face.png"
    face.save(target)
    log(f"face: box ({x},{y},{w},{h}) -> {target.name}")
    return target


def clean_floating_islands(workspace: pathlib.Path, mesh: pathlib.Path, log) -> dict | None:
    """Drop detached hallucinated slabs while keeping legitimate separate parts.

    Pixal3D occasionally emits two thin wings beside a full-body subject. They
    are disconnected and lie far outside the body, so a geometric island pass
    removes them without touching the embedded texture or UV atlas.
    """
    if os.environ.get("SF_REMOVE_FLOATING", "1") == "0":
        return None
    script = workspace / "filter_glb_components.py"
    if not script.is_file():
        log("clean: filter_glb_components.py missing; keeping raw mesh")
        return None
    output = mesh.with_name("mesh-clean.glb")
    report_path = mesh.with_name("component-report.json")
    command = [
        sys.executable, str(script), str(mesh), str(output), str(report_path),
        "--preserve-components", "--remove-floating",
        "--floating-margin", os.environ.get("SF_FLOATING_MARGIN", "0.15"),
        "--max-floating-area-ratio", os.environ.get("SF_FLOATING_MAX_AREA", "0.15"),
    ]
    try:
        completed = subprocess.run(command, stdout=subprocess.PIPE, stderr=subprocess.STDOUT,
                                   text=True, timeout=900)
    except Exception as exc:  # noqa: BLE001 - cleanup must never fail the job
        log(f"clean: failed ({exc}); keeping raw mesh")
        return None
    if completed.returncode != 0 or not output.is_file() or output.stat().st_size == 0:
        log(f"clean: failed (exit {completed.returncode}) {completed.stdout[-300:]}")
        output.unlink(missing_ok=True)
        return None
    try:
        report = json.loads(report_path.read_text(encoding="utf-8"))
    except Exception:
        report = {"facesBefore": None, "facesAfter": None, "floatingRemoved": []}
    if (not report.get("facesAfter") or not report.get("facesBefore")
            or report["facesAfter"] < 0.9 * report["facesBefore"]):
        log("clean: excessive removal or missing metrics; retaining original")
        output.unlink(missing_ok=True)
        return {**report, "applied": False}
    output.replace(mesh)
    report["applied"] = True
    removed = report.get("floatingRemoved") or []
    log(f"clean: removed {len(removed)} floating island(s), "
        f"{report.get('removedFaces', 0)} faces")
    return report


def valid_projection_file(path: pathlib.Path) -> bool:
    """Check the GLB container before switching the optional viewer asset."""
    try:
        with path.open("rb") as stream:
            magic, version, size, length, kind = struct.unpack("<4sIIII", stream.read(20))
            if (magic != b"glTF" or version != 2 or size != path.stat().st_size
                    or kind != 0x4E4F534A or length > min(size - 28, 64 * 1024**2)):
                return False
            doc = json.loads(stream.read(length))
            blob, kind = struct.unpack("<II", stream.read(8))
            return (kind == 0x004E4942 and blob > 0 and stream.tell() + blob == size
                    and bool(doc.get("meshes")) and bool(doc.get("images"))
                    and all("bufferView" in image for image in doc["images"]))
    except (OSError, struct.error, ValueError, TypeError, AttributeError):
        return False


def projection_rejection(stats: dict, protected: bool = False) -> str | None:
    """Reject ambiguous fits and regressions before publishing the optional atlas."""
    def valid(key):
        value = stats.get(key)
        return type(value) in (float, int) and math.isfinite(value) and 0 <= value <= 1

    if not all(valid(k) for k in ("iou", "mae_original", "mae_projected", "coverage")):
        return "invalid-metrics"
    if stats["coverage"] == 0:
        return "empty-projection"
    if stats["iou"] < 0.75:
        return "poor-alignment"
    if protected and (not valid("protected_mae") or not stats.get("protected_pixels")
                      or stats["protected_mae"] > 0.01):
        return "face-drift"
    if stats["mae_projected"] >= stats["mae_original"] * 0.98:
        return "insufficient-gain"
    return None


def project_texture(workspace: pathlib.Path, mesh: pathlib.Path, image: pathlib.Path,
                    script: pathlib.Path, log) -> dict | None:
    """Re-project the photo onto the mesh base colour with headless Blender."""
    fit_mask = subject_mask(image, workspace, log)
    if fit_mask is None:
        return None
    mask = fit_mask
    face_script = workspace / "face_box.py"
    restricted = face_mask(fit_mask, image, workspace, face_script, log) if face_script.is_file() else None
    if PROJECT_SCOPE == "face":
        if restricted is None:
            # No face (objects, creatures, back views): project the whole subject
            # instead. The quality gate (IoU + colour error) still guards it.
            log("project: no face detected, projecting whole subject mask")
            mask = fit_mask
        else:
            mask = restricted
    out = workspace / "mvs" / "mesh-projected.glb"
    candidate = out.with_name(f"candidate-{uuid.uuid4().hex}.glb")
    command = [
        BLENDER, "-b", "--factory-startup", "--python-exit-code", "1", "--python", str(script), "--",
        "--mesh", str(mesh), "--input", str(image), "--mask", str(mask),
    ]
    if fit_mask is not None and fit_mask != mask:
        command += ["--fit-mask", str(fit_mask)]
    if PROJECT_SCOPE != "face" and restricted is not None:
        command += ["--protect", str(restricted)]
    command += ["--out", str(candidate)]
    log("project: " + " ".join(command))
    try:
        completed = subprocess.run(command, cwd=str(workspace), stdout=subprocess.PIPE,
                                   stderr=subprocess.STDOUT, text=True, timeout=1800)
        if completed.returncode or not candidate.is_file() or candidate.stat().st_size < 20:
            log(f"project: renderer failed ({completed.returncode}) {completed.stdout[-250:]}")
            return {"accepted": False, "reason": "render-failed"}
        stats = None
        for line in completed.stdout.splitlines():
            if line.startswith("RESULT "):
                try:
                    stats = json.loads(line[len("RESULT "):])
                except ValueError:
                    stats = None
        if not isinstance(stats, dict):
            return {"accepted": False, "reason": "no-result"}
        reason = projection_rejection(stats, "--protect" in command)
        if reason:
            log(f"project: rejected {reason}")
            return {**stats, "accepted": False, "reason": reason}
        if not valid_projection_file(candidate):
            return {**stats, "accepted": False, "reason": "invalid-glb"}
        candidate.replace(out)
    finally:
        candidate.unlink(missing_ok=True)
    # A cheap LOD pair for the viewer, derived from the projected mesh.
    lods = workspace / "build_lods.py"
    if lods.is_file():
        import tempfile
        try:
            with tempfile.TemporaryDirectory(dir=workspace, prefix="proj-") as temp:
                staging = pathlib.Path(temp)
                source_mesh = staging / out.name
                shutil.copy(out, source_mesh)
                subprocess.run([PY, str(lods), str(source_mesh)], check=True,
                               stdout=subprocess.DEVNULL, stderr=subprocess.DEVNULL, timeout=900)
                for name, target in (("lod1.glb", "mesh-projected-lod1.glb"),
                                     ("preview.glb", "mesh-projected-preview.glb")):
                    source = staging / name
                    if valid_projection_file(source):
                        source.replace(out.with_name(target))
        except (OSError, subprocess.SubprocessError) as exc:
            log(f"project: full resolution available, LOD generation failed: {exc}")
    return {**stats, "accepted": True}


def start_watcher(prompt_id: str, client_id: str, state: dict) -> None:
    """Track the executing node and sampler step over ComfyUI's websocket.

    ComfyUI has no REST endpoint for step progress, and it routes execution
    events only to the client_id that submitted the prompt, so this must reuse
    the same id. It needs aiohttp, which only the ComfyUI venv has; without it
    the job still runs, just with coarser progress.
    """
    try:
        import aiohttp  # noqa: F401  (import checked here, used in the thread)
    except ImportError:
        return

    async def run() -> None:
        import aiohttp

        try:
            async with aiohttp.ClientSession() as session:
                async with session.ws_connect(
                    f"{COMFY_WS}?clientId={client_id}", heartbeat=30
                ) as ws:
                    async for message in ws:
                        if message.type != aiohttp.WSMsgType.TEXT:
                            continue
                        try:
                            payload = json.loads(message.data)
                        except ValueError:
                            continue
                        kind = payload.get("type")
                        data = payload.get("data") or {}
                        owner = data.get("prompt_id")
                        if owner and owner != prompt_id:
                            continue
                        with state["lock"]:
                            if kind == "execution_cached":
                                state["executed"].update(
                                    str(node) for node in data.get("nodes") or []
                                )
                            elif kind == "executing":
                                node = data.get("node")
                                node = None if node is None else str(node)
                                if state["node"] and state["node"] != node:
                                    state["executed"].add(state["node"])
                                state["node"] = node
                                state["step"] = state["steps"] = None
                            elif kind == "progress":
                                state["node"] = str(data.get("node") or state["node"] or "")
                                state["step"] = data.get("value")
                                state["steps"] = data.get("max")
                                if state["node"]:
                                    state["executed"].add(state["node"])
                            elif kind in ("execution_error", "execution_interrupted"):
                                state["error"] = json.dumps(data)[:600]
                            elif kind == "execution_success":
                                state["finished"] = True
        except Exception as exc:  # the poll loop still covers progress
            with state["lock"]:
                state["wsError"] = f"{type(exc).__name__}: {exc}"[:200]

    threading.Thread(target=lambda: asyncio.run(run()), daemon=True).start()


def wait(prompt_id: str, timeout: int = 3600, tick=None) -> dict:
    deadline = time.time() + timeout
    while time.time() < deadline:
        with urllib.request.urlopen(f"{COMFY}/history/{prompt_id}", timeout=30) as response:
            history = json.loads(response.read())
        entry = history.get(prompt_id)
        if entry:
            status = entry.get("status", {})
            if status.get("status_str") == "error":
                raise RuntimeError(f"ComfyUI execution error: {json.dumps(status)[:800]}")
            if status.get("completed"):
                return entry
        if tick:
            tick(queue_position(prompt_id))
        time.sleep(2)
    raise RuntimeError("timeout waiting for ComfyUI")


def smart_asset(workspace, target, script, quality, log):
    """Only publish a completed bake. Retry the standard cage on detail failure."""
    for detail in ([True, False] if quality == "high" else [False]):
        candidate = target.with_name(f"smart-{uuid.uuid4().hex}.glb")
        command = [BLENDER, "-b", "--factory-startup", "--python-exit-code", "1",
                   "--python", str(script), "--", "--input", str(target), "--output", str(candidate),
                   "--target-faces", str(SMART_FACES * (2 if detail else 1)),
                   "--texture-size", str(SMART_TEXTURE)]
        if detail:
            command.append("--detail")
        try:
            completed = subprocess.run(command, cwd=str(workspace), stdout=subprocess.PIPE,
                                       stderr=subprocess.STDOUT, text=True, timeout=600)
            report = next((json.loads(line[len("SMART_RESULT "):])
                           for line in completed.stdout.splitlines() if line.startswith("SMART_RESULT ")), None)
            if (completed.returncode or not report or not valid_projection_file(candidate)
                    or not report.get("faces") or report.get("nonManifoldEdges", 0)
                    or (detail and report.get("boundaryEdges", 0))):
                log(f"smart: rejected detail={detail} {completed.stdout[-320:]}")
                continue
            candidate.replace(target.with_name("smart.glb"))
            log(f"smart: {report}")
            return report
        except (OSError, ValueError, subprocess.SubprocessError) as exc:
            log(f"smart: detail={detail} failed: {exc}")
        finally:
            candidate.unlink(missing_ok=True)
    return None


def main() -> int:
    parser = argparse.ArgumentParser()
    parser.add_argument("--image", required=True)
    parser.add_argument("--api", required=True)
    parser.add_argument("--workspace", required=True)
    parser.add_argument("--quality", default="standard", choices=sorted(QUALITY))
    parser.add_argument("--mode", default="single", choices=sorted(MODES))
    parser.add_argument("--lods", default="/root/spatialforge-rebuild/build_lods.py")
    parser.add_argument("--log", default=None)
    parser.add_argument("--quality-spec", default="")
    args = parser.parse_args()
    if args.quality_spec:
        apply_quality_spec(args.quality, args.quality_spec)

    workspace = pathlib.Path(args.workspace)
    (workspace / "mvs").mkdir(parents=True, exist_ok=True)
    started = time.time()
    log = Log(args.log)

    progress = workspace / "progress.json"

    def report(stage: str, **extra) -> None:
        payload = {"stage": stage, "status": "running", "startedAt": int(started), **extra}
        temporary = progress.with_suffix(".tmp")
        temporary.write_text(json.dumps(payload, ensure_ascii=False), encoding="utf-8")
        temporary.replace(progress)

    report("preparing", quality=args.quality, mode=args.mode)
    log(f"preparing: quality={args.quality} mode={args.mode} image={args.image}")

    image = pathlib.Path(args.image)
    if args.mode == "auto":
        # SEVA needs the whole card; ComfyUI reloads its weights when the
        # multiview prompt is submitted afterwards.
        report("seva", quality=args.quality)
        free_comfy(log)
        image = seva_turnaround(image, workspace, log)
        log(f"auto: using turnaround sheet {image}")
    staged = COMFY_INPUT / f"pixal-{uuid.uuid4().hex[:8]}{image.suffix}"
    shutil.copy(image, staged)

    mode = MODES[args.mode]
    prompt = apply_quality(json.loads(pathlib.Path(args.api).read_text(encoding="utf-8")), args.quality)
    prefix = f"3d/pixal-{uuid.uuid4().hex[:8]}"
    prompt[mode["input"]]["inputs"]["image"] = staged.name
    prompt[mode["save"]]["inputs"]["filename_prefix"] = prefix
    if mode["crops"]:
        # The template's crop rectangles are tuned to its own sample sheet;
        # equal quarters of whatever sheet was uploaded are used instead.
        with Image.open(image) as sheet:
            sheet_width, sheet_height = sheet.size
        step = sheet_width / len(mode["crops"])
        for index, node in enumerate(mode["crops"]):
            left = round(index * step)
            prompt[node]["inputs"]["crop_region"] = {
                "x": left,
                "y": 0,
                "width": round((index + 1) * step) - left,
                "height": sheet_height,
            }
        log(f"multiview sheet {sheet_width}x{sheet_height} split into {len(mode['crops'])} views")
    total_nodes = len(prompt)
    client_id = uuid.uuid4().hex

    prompt_id = post(prompt, client_id)
    log(f"generating: promptId={prompt_id} nodes={total_nodes}")
    report("generating", promptId=prompt_id)

    state = {
        "lock": threading.Lock(),
        "executed": set(),
        "node": None,
        "step": None,
        "steps": None,
        "error": None,
        "finished": False,
    }
    start_watcher(prompt_id, client_id, state)

    reported_node: str | None = None
    reported_ws_error = False

    def tick(position: int | None) -> None:
        nonlocal reported_node, reported_ws_error
        with state["lock"]:
            node = state["node"]
            step, steps = state["step"], state["steps"]
            executed = len(state["executed"])
            error = state["error"]
            ws_error = state.get("wsError")
        if error:
            raise RuntimeError(f"ComfyUI execution error: {error}")
        if ws_error and not reported_ws_error:
            reported_ws_error = True
            log(f"progress websocket unavailable ({ws_error}); falling back to queue polling")
        extra = {"promptId": prompt_id, "elapsedSeconds": int(time.time() - started)}
        if position is not None:
            extra["queuePosition"] = position
        if node:
            class_type = (prompt.get(node) or {}).get("class_type", node)
            extra["nodeId"] = node
            extra["nodeLabel"] = NODE_LABELS.get(class_type, class_type)
            extra["nodeIndex"] = executed
            extra["nodeCount"] = total_nodes
            if node != reported_node:
                reported_node = node
                log(f"executing {executed}/{total_nodes} {extra['nodeLabel']} ({class_type})")
        if step and steps:
            extra["step"] = step
            extra["steps"] = steps
        if node and total_nodes:
            fraction = (executed + (step / steps if step and steps else 0)) / total_nodes
            with state["lock"]:
                # Node switches drop the intra-node step fraction, which can
                # make the bar go backwards; keep the highest value seen.
                best = max(state.get("fraction") or 0.0, fraction)
                state["fraction"] = best
            extra["fraction"] = round(min(1.0, max(0.0, best)), 3)
        report("generating", **extra)

    report("generating", promptId=prompt_id)
    entry = wait(prompt_id, tick=tick)
    report("postprocess", promptId=prompt_id)
    log("postprocess: comfyui finished, building preview LODs")

    outputs = entry.get("outputs", {})
    result_3d = outputs.get(mode["save"], {}).get("3d") or []
    if not result_3d:
        raise RuntimeError(f"ComfyUI finished without a 3D output: {json.dumps(outputs)[:500]}")
    item = result_3d[0]
    produced = COMFY_OUTPUT / item.get("subfolder", "") / item["filename"]
    target = workspace / "mvs" / "mesh.glb"
    shutil.copy(produced, target)
    cleanup = clean_floating_islands(workspace, target, log)

    # Texture / normal super-resolution before any downstream step so LODs,
    # projection and the thumbnail all take the enhanced maps.
    sr_report = None
    sr_script = workspace / "sr_enhance.py"
    if (
        SR_ENHANCE
        and sr_script.is_file()
        and pathlib.Path(SR_BASE_MODEL).is_file()
        and pathlib.Path(SR_NORMAL_MODEL).is_file()
    ):
        report("enhancing", promptId=prompt_id, elapsedSeconds=int(time.time() - started))
        log("enhance: running texture/normal super-resolution")
        try:
            completed = subprocess.run(
                [sys.executable, str(sr_script), "--mesh", str(target),
                 "--base-model", SR_BASE_MODEL, "--normal-model", SR_NORMAL_MODEL],
                stdout=subprocess.PIPE, stderr=subprocess.STDOUT, text=True, timeout=900,
            )
            for line in completed.stdout.splitlines():
                if line.startswith("SR_RESULT "):
                    try:
                        sr_report = json.loads(line[len("SR_RESULT "):])
                    except ValueError:
                        sr_report = None
            tail = completed.stdout.splitlines()[-1] if completed.stdout.splitlines() else ""
            log(f"enhance: exit {completed.returncode} {tail[:160]}")
        except Exception as exc:
            log(f"enhance: failed ({exc})")

    # Web deliverables: the site streams preview.glb instead of the full mesh.
    lods = pathlib.Path(args.lods)
    if lods.is_file():
        subprocess.run([PY, str(lods), str(target)], check=False,
                       stdout=subprocess.DEVNULL, stderr=subprocess.DEVNULL)

    projection = None
    if args.mode == "single" and PROJECT_TEXTURE:
        script = workspace / "project_texture.py"
        if script.is_file() and pathlib.Path(BLENDER).is_file():
            report("projecting", promptId=prompt_id,
                   elapsedSeconds=int(time.time() - started))
            # ComfyUI offloads the pixal weights itself if BiRefNet needs room;
            # avoid /free so the next job does not pay a full model reload.
            try:
                projection = project_texture(workspace, target, pathlib.Path(args.image),
                                             script, log)
            except Exception as exc:  # projection is a bonus, never fail the job
                log(f"project: failed ({exc})")
        else:
            log("project: skipped (blender or script missing)")

    # Smart Mesh: clean low-poly quad deliverable retopologized from the
    # finished mesh with automatic UVs and baked PBR maps.
    smart_report = None
    if SMART_MESH:
        script = workspace / "smart_mesh.py"
        if script.is_file() and pathlib.Path(BLENDER).is_file():
            report("smart_mesh", promptId=prompt_id, elapsedSeconds=int(time.time() - started))
            log("smart: running QuadriFlow retopology")
            try:
                smart_report = smart_asset(workspace, target, script, args.quality, log)
            except Exception as exc:
                log(f"smart: failed ({exc})")
        else:
            log("smart: skipped (blender or script missing)")

    # 3D thumbnail for gallery/home cards (headless Blender, Cycles CPU).
    thumb_script = workspace / "render_thumb.py"
    if thumb_script.is_file() and pathlib.Path(BLENDER).is_file():
        thumb_src = target.with_name("preview.glb")
        if not thumb_src.is_file():
            thumb_src = target
        try:
            subprocess.run(
                [BLENDER, "-b", "--factory-startup", "--python", str(thumb_script), "--",
                 "--input", str(thumb_src), "--output", str(workspace / "mvs" / "thumb.png"),
                 "--size", "640"],
                stdout=subprocess.DEVNULL, stderr=subprocess.DEVNULL, timeout=300)
        except Exception as exc:
            log(f"thumb: failed ({exc})")

    budget = QUALITY[args.quality]
    stats = {"seconds": round(time.time() - started, 1), "quality": args.quality,
             "texture": budget["texture"], "faces": budget["decimate"],
             "bytes": target.stat().st_size,
             "promptId": prompt_id, "source": item["filename"],
             "cleanup": cleanup}
    if target.with_name("preview.glb").is_file():
        stats["previewBytes"] = target.with_name("preview.glb").stat().st_size
    if target.with_name("lod1.glb").is_file():
        stats["lod1Bytes"] = target.with_name("lod1.glb").stat().st_size
    if target.with_name("smart.glb").is_file():
        stats["smartBytes"] = target.with_name("smart.glb").stat().st_size

    # Only the source-view projection is evaluated here.
    quality_status = "completed"
    quality_note = None
    if isinstance(projection, dict):
        if projection.get("accepted") is True:
            quality_status = "needs_review"
            quality_note = "参考视角贴图检查通过，背面、细节和几何完整度仍待复核。"
        else:
            quality_status = "texture_check_failed"
            quality_note = "自动重投影未通过阈值，已保留模型原始贴图"
    result = {"schemaVersion": 1, "status": "completed", "model": "Pixal3D", "execution": "remote",
              "qualityTier": f"pixal3d-{args.quality}", "qualityStatus": quality_status,
              "qualityNote": quality_note,
              "mesh": "mesh.glb", "scaleCalibrated": False, "ueValidated": False,
              "collision": None, "lods": [], "pixal": stats,
              "cleanup": cleanup, "projection": projection, "sr": sr_report,
              "smart": smart_report, "elapsedSeconds": int(time.time() - started)}
    temp_result = workspace / "result.json.tmp"
    temp_result.write_text(json.dumps(result, ensure_ascii=False), encoding="utf-8")
    temp_result.replace(workspace / "result.json")
    log(json.dumps(stats, ensure_ascii=False))
    return 0


def _write_crash_result(exc: BaseException) -> None:
    """Leave a result.json behind so the runner reports the real error."""
    import sys
    import traceback
    traceback.print_exc()
    argv = sys.argv[1:]
    workspace = None
    for i, arg in enumerate(argv):
        if arg == "--workspace" and i + 1 < len(argv):
            workspace = pathlib.Path(argv[i + 1])
        elif arg.startswith("--workspace="):
            workspace = pathlib.Path(arg.split("=", 1)[1])
    if workspace is None:
        return
    try:
        (workspace / "result.json").write_text(
            json.dumps({"status": "failed",
                        "error": (f"{type(exc).__name__}: {exc}")[:2000]},
                       ensure_ascii=False),
            encoding="utf-8",
        )
    except OSError:
        pass


if __name__ == "__main__":
    try:
        raise SystemExit(main())
    except SystemExit:
        raise
    except BaseException as exc:  # noqa: BLE001 - report, never die silently
        _write_crash_result(exc)
        raise SystemExit(1)
