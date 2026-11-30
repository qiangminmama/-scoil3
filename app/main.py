import hashlib
import io
import json
import os
import re
import time
import shlex
import zipfile
import tempfile
from contextlib import asynccontextmanager
from pathlib import Path
from threading import Event, Thread
from typing import Annotated
from uuid import UUID, uuid4

from fastapi import FastAPI, File, Form, HTTPException, Request, Response, UploadFile
from pydantic import BaseModel, Field
from fastapi.responses import FileResponse, JSONResponse, PlainTextResponse, StreamingResponse
from fastapi.staticfiles import StaticFiles
from PIL import Image, ImageOps
from dotenv import load_dotenv

load_dotenv(Path(__file__).resolve().parents[1] / ".env")

from app.generated_views import (
    ANGLES,
    GatewayConfig,
    ImageGenerationError,
    create_views,
    gateway_reachable,
    parallax_report,
    save_views,
    split_contact_sheet,
    ssh_views,
)
from app.store import Store
from app.reference_input import INPUT_VERSION, prepare_reference
from app import local_reconstruction
from app import payments
from app.remote import RemoteError
from app.local_world import router as local_worlds_router
from app.map_world import router as map_worlds_router
from app.seva_views import router as seva_views_router
from industrial_cad.models import BracketParameters
from industrial_cad.models import DesignInstruction, DesignSession, feature_tree
from industrial_cad.model_client import edit_with_model
from industrial_cad.sessions import DesignSessions
from industrial_cad.service import generate_bracket, generate_sketch_document, remote_file
from industrial_cad.sketch_recognition import create_envelope_document, recognize_sketch

ROOT = Path(os.environ.get("SF_DATA_DIR", Path(__file__).resolve().parents[1] / "data"))
store = Store(ROOT)
billing = payments.Billing(store)
design_sessions = DesignSessions(ROOT)


@asynccontextmanager
async def lifespan(_: FastAPI):
    stop = Event()
    if local_reconstruction.enabled():
        Thread(target=local_reconstruction.run_worker, args=(store, stop), daemon=True).start()
    try:
        yield
    finally:
        stop.set()


app = FastAPI(title="Scoil3", version="0.1.0", lifespan=lifespan)


@app.exception_handler(payments.BillingError)
async def billing_error(_: Request, exc: payments.BillingError):
    return JSONResponse(
        status_code=exc.status,
        content={"detail": str(exc), "code": exc.code, "balance": exc.balance},
    )
app.include_router(local_worlds_router)  # self-hosted reconstructions: /api/local-worlds/*
app.include_router(map_worlds_router)
app.include_router(seva_views_router)  # camera-consistent multi-view frame sets
WEB = Path(__file__).resolve().parents[1] / "web"
DIST = Path(__file__).resolve().parents[1] / "frontend" / "dist"
KITS = ROOT / "kits"  # CC0 Kenney GLB asset kits (data/kits/<kit>/<model>.glb)
if WEB.is_dir():
    app.mount("/web", StaticFiles(directory=WEB), name="web")
if KITS.is_dir():
    app.mount("/kits", StaticFiles(directory=KITS), name="kits")
if (WEB.parent / "frontend/node_modules/three").is_dir():
    app.mount("/vendor/three", StaticFiles(directory=WEB.parent / "frontend/node_modules/three"), name="three")
if DIST.exists():
    app.mount("/assets", StaticFiles(directory=DIST / "assets"), name="assets")


def queue_worker_status():
    if local_reconstruction.enabled():
        return {"online": True, "process_alive": True, "mode": "local", "seva": False}
    now = time.time()
    candidates = []
    for path in ROOT.glob("runner-*.heartbeat.json"):
        try:
            data = json.loads(path.read_text(encoding="utf-8"))
            age = max(0, now - float(data.get("heartbeat_at", 0)))
            if age <= 15:
                data["age_seconds"] = int(age)
                candidates.append(data)
        except (OSError, ValueError, TypeError, json.JSONDecodeError):
            continue
    if not candidates:
        return {"online": False, "process_alive": False, "mode": "remote", "target": "A",
                "reason": "queue_runner_offline"}
    newest = max(candidates, key=lambda item: item.get("heartbeat_at", 0))
    process_alive = newest.get("age_seconds", 999) <= 15
    return {
        **newest,
        "mode": "remote",
        "process_alive": process_alive,
        "online": process_alive and newest.get("status") in ("idle", "running"),
        "target": newest.get("host", "A"),
        # Runtime/model prerequisites are checked directly by the active runner.
        "seva": newest.get("seva", False),
        "mvs": newest.get("mvs", False),
    }


def billing_client(request: Request | None) -> str:
    """Anonymous but stable browser identity used for credits and orders.

    This is intentionally not authentication: a self-hosted single-tenant
    install has no account system. Put a real login in front of it before
    selling to mutually untrusted customers.
    """
    raw = (request.headers.get("x-sf-client") if request else "") or ""
    raw = raw.strip()[:64]
    return raw if re.fullmatch(r"[A-Za-z0-9._-]{6,64}", raw) else "anonymous"


@app.get("/")
def home():
    if (DIST / "index.html").is_file():
        return FileResponse(
            DIST / "index.html",
            headers={"Cache-Control": "no-store, must-revalidate"},
        )
    return FileResponse(WEB / "index.html")


@app.get("/studio-classic")
def studio_classic():
    return FileResponse(WEB / "studio.html")


@app.get("/classic")
def classic():
    return FileResponse(WEB / "index.html")


@app.get("/industrial")
def industrial_home():
    return FileResponse(WEB / "industrial.html")


@app.post("/api/industrial/sketches")
def create_from_sketch(
    sketch: UploadFile = File(...),
    width_mm: float = Form(..., gt=1, le=5000),
    depth_mm: float = Form(..., gt=0.1, le=2000),
    operation: str = Form("extrude"),
    pocket_depth_mm: float | None = Form(None, gt=0, le=2000),
    height_mm: float | None = Form(None, gt=1, le=5000),
):
    raw = sketch.file.read(20 * 1024**2 + 1)
    if len(raw) > 20 * 1024**2:
        raise HTTPException(413, "草图文件不能超过20 MiB")
    try:
        if operation == "envelope":
            if height_mm is None:
                raise ValueError("安装包络模式必须输入高度")
            document = create_envelope_document(
                raw, width_mm, height_mm, depth_mm
            )
        else:
            document = recognize_sketch(
                raw, width_mm, depth_mm, operation, pocket_depth_mm
            )
        manifest = generate_sketch_document(document)
    except RemoteError as exc:
        raise HTTPException(502, str(exc)) from None
    except (ValueError, RuntimeError) as exc:
        raise HTTPException(422, str(exc)) from None
    return {"document": document, "manifest": manifest}


@app.post("/api/industrial/brackets")
def create_bracket(parameters: BracketParameters):
    try:
        return generate_bracket(parameters)
    except RemoteError as exc:
        raise HTTPException(502, str(exc)) from None
    except RuntimeError as exc:
        raise HTTPException(422, str(exc)) from None


@app.post("/api/industrial/sessions", response_model=DesignSession)
def create_design_session(parameters: BracketParameters):
    row = design_sessions.create(parameters)
    manifest = generate_bracket(parameters)
    return DesignSession(
        id=row["session_id"],
        version=row["version"],
        parameters=row["parameters"],
        feature_tree=feature_tree(row["parameters"]),
        operations=row["operations"],
        manifest=manifest,
        summary=row["summary"],
    )


@app.post(
    "/api/industrial/sessions/{session_id}/instructions",
    response_model=DesignSession,
)
def revise_design(session_id: str, request: DesignInstruction):
    current = design_sessions.get(session_id)
    if current is None:
        raise HTTPException(404, "Design session not found")
    try:
        edit = edit_with_model(current["parameters"], request.instruction)
        manifest = generate_bracket(edit.parameters)
    except RemoteError as exc:
        raise HTTPException(502, str(exc)) from None
    except (ValueError, RuntimeError) as exc:
        raise HTTPException(422, f"Model edit rejected: {exc}") from None
    version = current["version"] + 1
    design_sessions.save(
        session_id,
        version,
        edit.parameters,
        request.instruction,
        edit.summary,
        edit.assumptions,
        edit.operations,
    )
    return DesignSession(
        id=session_id,
        version=version,
        parameters=edit.parameters,
        feature_tree=feature_tree(edit.parameters),
        operations=edit.operations,
        manifest=manifest,
        summary=edit.summary,
        assumptions=edit.assumptions,
    )


@app.get("/api/industrial/sessions/{session_id}/history")
def design_history(session_id: str):
    if design_sessions.get(session_id) is None:
        raise HTTPException(404, "Design session not found")
    return design_sessions.history(session_id)


@app.get("/api/industrial/designs/{design_id}/{filename}")
def industrial_file(design_id: str, filename: str):
    try:
        remote, path, size = remote_file(design_id, filename)
    except (FileNotFoundError, RemoteError):
        raise HTTPException(404, "CAD artifact not found") from None
    media_types = {
        "model.step": "application/step",
        "drawing.dxf": "application/dxf",
        "preview.stl": "model/stl",
        "manifest.json": "application/json",
    }
    disposition = "inline" if filename == "preview.stl" else "attachment"
    return StreamingResponse(
        remote.stream(path),
        media_type=media_types[filename],
        headers={
            "Content-Disposition": f'{disposition}; filename="{design_id}-{filename}"',
            "Content-Length": str(size),
            "Cache-Control": "private, no-store",
        },
    )


@app.get("/api/jobs")
def jobs():
    with store.connect() as conn:
        rows = conn.execute("SELECT * FROM jobs ORDER BY created DESC LIMIT 30").fetchall()
    return [dict(row) for row in rows]


def completed_mesh(job_id: str):
    row = store.get(job_id)
    if row is None:
        raise HTTPException(404, "Job not found")
    if row["status"] != "completed":
        raise HTTPException(409, "Mesh generation is not complete")
    return row, ROOT / "outputs" / job_id / "mesh.glb"


def remote_mesh_response(job_id: str, disposition: str):
    # Pull-once-then-serve-locally: browser fetches over the flaky SSH stream
    # produce truncated GLBs ("Invalid typed array length"). Instead the API
    # pulls the full file once over SSH (base64-safe), validates the GLB
    # header, caches it, and every later request is served from disk.
    import base64 as _b64
    import struct as _struct
    from app.remote import Remote, RemoteError
    row = store.get(job_id)
    if row is None:
        raise HTTPException(404, "Job not found")
    workspace = row.get("remote_workspace") if row else None
    workspace = workspace or f"/root/spatialforge-rebuild/jobs/{job_id}"
    if row["request_key"].startswith("mvs-v1:"):
        remote_path = f"{workspace}/mvs/mesh.glb"
    elif row["request_key"].startswith(("triposr-v1:", "seva-mvs-v1:")):
        remote_path = f"{workspace}/output/0/mesh.glb" if row["request_key"].startswith("triposr-v1:") else f"{workspace}/mvs/mesh.glb"
    else:
        raise HTTPException(404, "Remote mesh path is unknown")
    local_path = ROOT / "outputs" / job_id / "mesh.glb"
    local_path.parent.mkdir(parents=True, exist_ok=True)
    try:
        remote = Remote()
        size = int(remote.command(f"stat -c %s -- {shlex.quote(remote_path)}", timeout=30))
        # kick off a detached pscp pull once; it survives this request and
        # completes on its own — the endpoint serves whatever is cached now
        marker = local_path.with_suffix(".pulling")
        if not marker.exists() and not (local_path.is_file() and _glb_intact(local_path)):
            marker.write_text("pulling")
            import subprocess as _sp
            env = {**os.environ, "SF_REMOTE_PASSWORD": remote.password}
            _sp.Popen(
                [str(Path(os.environ.get("SF_PUTTY_DIR", r"C:\Program Files\PuTTY")) / "pscp.exe"),
                 "-batch", "-pw", env["SF_REMOTE_PASSWORD"],
                 "-P", str(remote.port),
                  "-hostkey", os.environ.get("SF_REMOTE_HOSTKEY", "SHA256:6sBj5Bm3V+zlayoAtgH2/LgsyfYSatpQt8i1W4TwX2Q"),
                 f"{remote.user}@{remote.host}:{remote_path}", str(local_path)],
                stdout=open(os.environ.get("SF_PULL_LOG", str(ROOT / "pull.log")), "ab"),
                stderr=subprocess.STDOUT, stdin=subprocess.DEVNULL, env=env,
                creationflags=0x00000008 | 0x00000200 | getattr(_sp, "CREATE_NO_WINDOW", 0),
            )
        if local_path.is_file() and _glb_intact(local_path):
            return FileResponse(
                local_path,
                media_type="model/gltf-binary",
                filename=f"Scoil3-{job_id}.glb",
                headers={"Cache-Control": "public, max-age=31536000, immutable"},
            )
        # not cached yet (or truncated partial) — client should retry shortly
        partial = local_path.stat().st_size if local_path.is_file() else 0
        return JSONResponse(
            {"status": "pulling", "bytes": partial, "total": size},
            status_code=202,
            headers={"Retry-After": "10"},
        )
    except RemoteError as exc:
        raise HTTPException(502, str(exc)) from None
    except HTTPException:
        raise
    except Exception as exc:
        raise HTTPException(502, f"mesh pull failed: {exc}") from None


def _glb_intact(path: Path) -> bool:
    try:
        size = path.stat().st_size
        if size < 12:
            return False
        with open(path, "rb") as f:
            if f.read(4) != b"glTF":
                return False
            f.read(4)  # version
            declared = int.from_bytes(f.read(4), "little")
        return declared == size
    except OSError:
        return False


@app.get("/api/jobs/{job_id}/mesh")
def mesh(job_id: str, remote: bool = False, lod: bool = False):
    row, path = completed_mesh(job_id)
    if remote:
        return remote_mesh_response(job_id, "inline")
    if lod:
        preview = path.with_name("preview.glb")
        if preview.is_file() and _glb_intact(preview):
            return FileResponse(
                preview,
                media_type="model/gltf-binary",
                filename=f"{job_id}-preview.glb",
                headers={"Cache-Control": "public, max-age=31536000, immutable"},
            )
    if path.is_file():
        try:
            intact = _glb_intact(path)
        except PermissionError:
            intact = None  # a background pull is writing it right now
        if intact is True:
            return FileResponse(
                path,
                media_type="model/gltf-binary",
                filename=f"{job_id}.glb",
                headers={"Cache-Control": "public, max-age=31536000, immutable"},
            )
        if intact is False:
            try:
                path.unlink()  # truncated cache — force a fresh pull
            except PermissionError:
                pass
        # locked/intact-false: fall through to remote pull path below
    if row.get("remote_workspace"):
        return remote_mesh_response(job_id, "inline")
    raise HTTPException(404, "Mesh is not available")


@app.get("/api/jobs/{job_id}/export")
def export_mesh(job_id: str):
    row, path = completed_mesh(job_id)
    if row.get("remote_workspace"):
        return remote_mesh_response(job_id, "attachment")
    if path.is_file():
        if not _glb_intact(path):
            path.unlink()
        else:
            return FileResponse(
                path,
                media_type="model/gltf-binary",
                filename=f"Scoil3-{job_id}.glb",
            )
    raise HTTPException(404, "Completed mesh is not available")


@app.get("/api/jobs/{job_id}/mesh.png")
def mesh_texture(job_id: str):
    row = store.get(job_id)
    path = ROOT / "outputs" / job_id / "mesh.png"
    if row is None or row["status"] != "completed" or not path.is_file():
        raise HTTPException(404, "Texture is not available")
    return FileResponse(path, media_type="image/png")


@app.get("/api/health")
def health():
    return {
        "status": "ok",
        "inference": "local-openmvs" if local_reconstruction.enabled() else "remote-only",
        "queue_worker": queue_worker_status(),
    }


class InquiryIn(BaseModel):
    kind: str  # support | order | business
    name: str
    email: str
    message: str
    plan: str | None = None


@app.post("/api/inquiries", status_code=201)
def create_inquiry(body: InquiryIn):
    if body.kind not in ("support", "order", "business"):
        raise HTTPException(422, "kind must be support | order | business")
    if "@" not in body.email or len(body.email) > 200:
        raise HTTPException(422, "valid email is required")
    if not body.name.strip() or not body.message.strip():
        raise HTTPException(422, "name and message are required")
    try:
        store.save_inquiry(body.kind, body.name, body.email, body.message, body.plan)
    except Exception as exc:
        raise HTTPException(500, "failed to save inquiry") from exc
    return {"ok": True}


@app.get("/api/inquiries")
def inquiries():
    return store.list_inquiries()


class AgentIn(BaseModel):
    prompt: str
    scene: dict | list | None = None   # compact scene summary with object ids
    history: list = []                 # [{role: user|assistant, content}] last turns
    assets: list = []                  # [{id, tags}] tagged reconstruction jobs


SCENE_CONTRACT = """你是 Scoil3 的 3D 场景导演,根据用户提示词与当前场景状态输出 JSON。
只输出一个 JSON 对象,禁止 Markdown 围栏和解释:{"ops":[...],"reply":"简短中文说明"}

【生成全新场景】{"op":"layout_set","layout":{...SceneLayout...}}
【逐对象编辑现有场景】(scene 字段里列出了对象 id)
{"op":"object_add","type":"building|tree|prop|water|path|model","spec":{同下字段}}
{"op":"object_move","id":"b1","x":6,"z":-2}
{"op":"object_remove","id":"t17"}
【氛围/地形微调】{"op":"layout_update","patch":{"hills":0~1.3,"roughness":0~1,"groundColor":"#hex","timeOfDay":"dawn|day|dusk|night","fog":0~0.9,"water":{"action":"add|remove|bigger|smaller","w":2~26,"d":2~26},"treeDensity":0.4~2}}
【无场景时的工作室图元】add/remove/transform/material/light/exposure(立方体等)
没有可执行操作时输出空 ops 并在 reply 里说明。

SceneLayout 字段(除 buildings/trees 外全部可选):
label:场景中文名
style:"gufeng|pastoral|forest|snow"(配色基调:古风/田园/森林/雪原)
terrain:{size:20~64, hills:0~1.3(起伏强度), roughness:0~1}
groundColor:"#rrggbb"
timeOfDay:"dawn|day|dusk|night"  fog:0~0.9
buildings:[{kind:"cottage|pavilion|windmill|watermill|tower(石塔,高地标)", x, z, rot(弧度), scale:0.4~3}]
trees:[{kind:"round|bamboo|pine", x, z, scale:0.4~2.5}] 少量点缀用;成片林木用 groves
groves:[{kind, cx, cz, radius:1.5~14, count:2~60, scale}] 表达"一片竹林/松林"
paths:[{x, z, w:0.8~20, d:0.8~24}]  water:[{x, z, w:2~26, d:2~26}]
河流/溪流用窄长形水面(w:2~4, d:12~20);湖/池塘用接近方形(w≈d)
props:[{kind:"lantern|rock|fence|bridge|tent|stall|banner|logs|stump|fountain", x, z, scale}]
models:[{jobId, x, z, targetSize:0.5~12}] 只能用 assets 里列出的 jobId(用户重建的模型)
camera:{shots:[{pos:[x,y,z], look:[x,y,z], dur:3~12}, ...3~4个], loop:true|false}

构图原则(决定画面好坏,务必遵守):
- 坐标系:x 向右,z 正方向朝向默认镜头;主景放在中心偏后(z 略负),前景留给观众
- 一个视觉焦点(主建筑或水面),其余围绕它分层:前景低矮(石/篱/草),中景主体,远景树丛围合
- 建筑错落布置,不要排成网格;朝向略有差异(rot ±0.5),间距≥6
- 水面贴近焦点;树成片成丛(clusters)而不是均匀撒点;湖边留岸线
- 道路从中景伸向镜头方向,可用两段错开的矩形近似蜿蜒
- 黄昏/夜晚加薄雾(0.2~0.4)最出画面;灯笼、亮窗与夜景搭配
- camera 镜头缓慢环绕焦点,高度 4~12,首镜从侧前方 35° 左右开始
编辑时优先 object_*(小步修改),推倒重来才用 layout_set;删除类指令精确引用 id。"""

AGENT_OPS = {
    "add", "remove", "transform", "material", "light", "ambient", "exposure",
    "spawn_layout", "layout_update", "layout_set",
    "object_add", "object_move", "object_remove",
}


def _extract_json(text: str):
    start, end = text.find("{"), text.rfind("}")
    if start < 0 or end <= start:
        return None
    try:
        return json.loads(text[start : end + 1])
    except json.JSONDecodeError:
        return None


def _agent_messages(body: AgentIn):
    messages = [{"role": "system", "content": SCENE_CONTRACT}]
    for h in body.history[-6:]:
        if isinstance(h, dict) and h.get("role") in ("user", "assistant") and h.get("content"):
            messages.append({"role": h["role"], "content": str(h["content"])[:1200]})
    context = {
        "scene": body.scene,
        "assets": body.assets,
        "instruction": body.prompt,
    }
    messages.append({"role": "user", "content": json.dumps(context, ensure_ascii=False)})
    return messages


def _mock_plan(body: AgentIn):
    """SF_LLM_MOCK=1 — deterministic plan for smoke tests, no LLM needed."""
    prompt = body.prompt or ""
    has_scene = isinstance(body.scene, dict) and body.scene.get("scene")
    if has_scene and any(k in prompt for k in ("移", "删", "去掉", "挪")):
        return {
            "ok": True, "source": "mock",
            "ops": [{"op": "object_move", "id": "b1", "x": 6, "z": -4}],
            "reply": "[mock] 已把 b1 移到 (6, -4)",
        }
    layout = {
        "label": "湖畔暮色(mock)",
        "style": "pastoral",
        "terrain": {"size": 42, "hills": 0.4, "roughness": 0.35},
        "groundColor": "#e8d9b5",
        "timeOfDay": "dusk",
        "fog": 0.3,
        "buildings": [
            {"kind": "cottage", "x": -3, "z": -5, "rot": 0.3, "scale": 1.2},
            {"kind": "cottage", "x": 4, "z": -4, "rot": -0.4, "scale": 0.9},
            {"kind": "cottage", "x": 0.5, "z": -9, "rot": 0.1, "scale": 1},
        ],
        "water": [{"x": 0, "z": 4, "w": 10, "d": 7}],
        "groves": [
            {"kind": "bamboo", "cx": -10, "cz": -2, "radius": 3.5, "count": 12},
            {"kind": "round", "cx": 9, "cz": 5, "radius": 4, "count": 10},
        ],
        "trees": [{"kind": "round", "x": -7, "z": 6, "scale": 1.2}],
        "paths": [{"x": 0, "z": -2, "w": 1.6, "d": 10}],
        "props": [
            {"kind": "lantern", "x": -1.8, "z": -1.5},
            {"kind": "lantern", "x": 1.8, "z": -1.5},
            {"kind": "rock", "x": 6, "z": 1},
        ],
        "camera": {
            "shots": [
                {"pos": [14, 6, 12], "look": [0, 1.2, -3], "dur": 6},
                {"pos": [0, 7, 16], "look": [0, 1.2, -3], "dur": 6},
                {"pos": [-14, 6, 12], "look": [0, 1.2, -3], "dur": 6},
            ],
            "loop": True,
        },
    }
    return {
        "ok": True, "source": "mock",
        "ops": [{"op": "layout_set", "layout": layout}],
        "reply": "[mock] 已生成测试场景:湖畔三屋 + 竹林 + 黄昏薄雾",
    }


RIVER_RE = re.compile(r"河|溪|stream|river", re.IGNORECASE)


def _sanitize_plan(plan, source: str, prompt: str = ""):
    ops = [
        o for o in (plan.get("ops") or [])
        if isinstance(o, dict) and o.get("op") in AGENT_OPS
    ][:24]
    # small models double-add water (object_add water + layout_update add in
    # one plan) — keep the object op, strip the duplicate patch
    has_water_add = any(
        o.get("op") == "object_add" and o.get("type") == "water" for o in ops
    )
    if has_water_add:
        for o in ops:
            if o.get("op") != "layout_update":
                continue
            patch = o.get("patch")
            if (
                isinstance(patch, dict)
                and isinstance(patch.get("water"), dict)
                and patch["water"].get("action") == "add"
            ):
                patch.pop("water")
                if not patch:
                    o["_drop"] = True
        ops = [o for o in ops if not o.get("_drop")]
    # small models also shape rivers as squares — when the prompt clearly asks
    # for a river/stream, force a narrow long water rect
    if has_water_add and RIVER_RE.search(prompt or ""):
        for o in ops:
            if o.get("op") == "object_add" and o.get("type") == "water":
                spec = o.get("spec")
                if isinstance(spec, dict) and isinstance(spec.get("w"), (int, float)) and isinstance(spec.get("d"), (int, float)):
                    if abs(spec["w"] - spec["d"]) < 3:  # square-ish → river
                        longest = max(spec["w"], spec["d"])
                        spec["w"] = 3.5
                        spec["d"] = min(26.0, max(14.0, longest * 1.6))
    return {
        "ok": True,
        "source": source,
        "ops": ops,
        "reply": str(plan.get("reply", ""))[:500],
    }


@app.post("/api/agent")
def agent(body: AgentIn):
    """Prompt → scene operations. Priority: SF_LLM_MOCK=1 (deterministic test
    mode) > self-hosted Qwen over SSH > ok:false — the client falls back to its
    local rule parser, never blocks. No third-party API is called."""
    if os.environ.get("SF_LLM_MOCK") == "1":
        return _mock_plan(body)

    # self-hosted Qwen scene agent reached over SSH (remote LLM
    # listens on localhost only) — same pattern as model_client.py
    try:
        from app.remote import Remote, RemoteError
        payload = json.dumps(
            {
                "prompt": body.prompt,
                "scene": body.scene,
                "history": body.history,
                "assets": body.assets,
            },
            ensure_ascii=True,
        )
        r = Remote()
        out = r.command(
            "curl -s -m 120 -X POST -H 'Content-Type: application/json' "
            f"--data-binary '{payload}' http://127.0.0.1:6389/scene",
            timeout=140,
        )
        plan = json.loads(out)
        return _sanitize_plan(plan, "ssh-qwen", body.prompt)
    except (RemoteError, json.JSONDecodeError, ValueError):
        pass  # fall through: client keeps its local rule parser as fallback

    return {"ok": False, "ops": [], "reply": "no LLM configured"}


class TagsIn(BaseModel):
    tags: str


@app.patch("/api/jobs/{job_id}/tags")
def set_job_tags(job_id: str, body: TagsIn):
    if store.get(job_id) is None:
        raise HTTPException(404, "Job not found")
    tokens = [t for t in body.tags.replace(",", " ").replace("，", " ").split() if t][:12]
    store.set_tags(job_id, " ".join(tokens)[:200])
    return store.get(job_id)


class SceneIn(BaseModel):
    name: str
    data: list


@app.get("/api/scenes")
def list_scenes():
    return store.list_scenes()


@app.post("/api/scenes", status_code=201)
def save_scene(body: SceneIn):
    name = body.name.strip()[:80]
    if not name:
        raise HTTPException(422, "scene name is required")
    return store.save_scene(name, json.dumps(body.data, ensure_ascii=False))


@app.put("/api/scenes/{scene_id}")
def update_scene(scene_id: str, body: SceneIn):
    name = body.name.strip()[:80]
    if not name:
        raise HTTPException(422, "scene name is required")
    row = store.update_scene(scene_id, name, json.dumps(body.data, ensure_ascii=False))
    if row is None:
        raise HTTPException(404, "Scene not found")
    return row


@app.delete("/api/scenes/{scene_id}")
def delete_scene(scene_id: str):
    if not store.delete_scene(scene_id):
        raise HTTPException(404, "Scene not found")
    return {"ok": True}



@app.post("/api/jobs", status_code=202)
def submit(http_request: Request, file: Annotated[UploadFile, File()]):
    raw = file.file.read(25 * 1024**2 + 1)
    if len(raw) > 25 * 1024**2:
        raise HTTPException(413, "Maximum upload is 25 MiB")
    try:
        with Image.open(io.BytesIO(raw)) as image:
            if image.width * image.height > 24_000_000 or min(image.size) < 256:
                raise ValueError("Image must be at least 256px per side and at most 24MP")
            image = ImageOps.exif_transpose(image).convert("RGB")
            buf = io.BytesIO()
            image.save(buf, "PNG")
    except (OSError, ValueError, Image.DecompressionBombError):
        raise HTTPException(422, "Invalid image: minimum 256px per side, maximum 24MP") from None
    content = buf.getvalue()
    digest = hashlib.sha256(content).hexdigest()
    inputs = ROOT / "inputs"
    inputs.mkdir(exist_ok=True)
    path = inputs / f"{digest}.png"
    # Immutable content-addressed input is complete before the job becomes visible.
    import tempfile
    with tempfile.NamedTemporaryFile(dir=inputs, delete=False) as tmp:
        tmp.write(content)
        temporary = Path(tmp.name)
    temporary.replace(path)
    owner = billing_client(http_request)
    charge_ref = f"single:{digest}"
    charge_state = billing.reserve(owner, charge_ref, reason="single")
    try:
        return store.submit(f"triposr-v1:{digest}", client_id=owner)
    except BaseException:
        if charge_state == "charged":
            billing.release(charge_ref)
        raise


@app.post("/api/seva-jobs", status_code=202)
def submit_seva_reconstruction(http_request: Request, file: Annotated[UploadFile, File()]):
    return _submit_seva(http_request, file)


@app.post("/api/seva-view-jobs", status_code=202)
def submit_seva_views(http_request: Request, file: Annotated[UploadFile, File()]):
    """Generate exactly 24 reference-conditioned frames on A, without reconstruction."""
    return _submit_seva(http_request, file, views_only=True)


def _submit_seva(http_request: Request, file: UploadFile, *, views_only: bool = False):
    kind = "seva-views-v1" if views_only else "seva-mvs-v1"
    worker = queue_worker_status()
    if local_reconstruction.enabled() or not worker.get("online"):
        raise HTTPException(503, "SEVA 图生 3D 需要在线的 A 服务器 GPU Worker。")
    if not worker.get("seva", False) or not worker.get("mvs", False):
        raise HTTPException(503, "SEVA A 机运行环境或 CUDA COLMAP/OpenMVS 工具未就绪，请先检查 A 机环境。")
    if (worker.get("host"), int(worker.get("port", 0))) != ("ip.fz8.suanlix.cn", 17348):
        raise HTTPException(503, "24 视图生成只允许 A 服务器 Worker，请检查连接配置。")
    raw = file.file.read(25 * 1024**2 + 1)
    if len(raw) > 25 * 1024**2:
        raise HTTPException(413, "图片不能超过 25 MiB。")
    try:
        content = prepare_reference(raw)
    except (OSError, ValueError, Image.DecompressionBombError):
        raise HTTPException(422, "无效图片：每边至少 256px，最大 24MP。") from None
    # New preprocessing must not return an old failed or visually broken result.
    digest = hashlib.sha256(INPUT_VERSION + content).hexdigest()
    owner = billing_client(http_request)
    with store.connect() as conn:
        row = conn.execute(
            "SELECT * FROM jobs WHERE request_key=? AND client_id=?", (f"{kind}:{digest}", owner)
        ).fetchone()
    if row:
        if views_only and row["status"] in {"failed", "canceled"}:
            return store.rebuild(row["id"])
        return dict(row)
    inputs = ROOT / "inputs"
    inputs.mkdir(exist_ok=True)
    path = inputs / f"{digest}.png"
    with tempfile.NamedTemporaryFile(dir=inputs, delete=False) as tmp:
        tmp.write(content)
        temporary = Path(tmp.name)
    temporary.replace(path)
    charge_ref = f"{kind}:{digest}"
    charged = billing.reserve(owner, charge_ref, reason="single")
    try:
        return store.submit(f"{kind}:{digest}", client_id=owner)
    except BaseException:
        if charged == "charged":
            billing.release(charge_ref)
        raise


@app.post("/api/reconstruction-jobs", status_code=202)
def submit_reconstruction(http_request: Request, files: list[UploadFile] = File(...)):
    return archive_reconstruction(files, client_id=billing_client(http_request))


def archive_reconstruction(files: list[UploadFile], *, preserve_png: bool = False,
                           client_id: str | None = None, ref: str | None = None):
    kind = "mvs-v1"
    if local_reconstruction.enabled():
        try:
            local_reconstruction.executables()
        except ValueError as exc:
            raise HTTPException(503, str(exc)) from exc
        kind = local_reconstruction.LOCAL_KIND
    worker = queue_worker_status()
    if not worker.get("online"):
        raise HTTPException(503, "重建需要在线的 A 服务器 GPU Worker。")
    if not worker.get("mvs", False):
        raise HTTPException(503, "A 服务器 CUDA COLMAP/OpenMVS 工具链未就绪，请启动更新后的 runner 并确认 /opt/colmap-cuda 与 /opt/mvs-cuda。")
    if not 3 <= len(files) <= 150:
        raise HTTPException(422, "Multi-view reconstruction requires 3 to 150 images")
    archive = io.BytesIO()
    hashes = set()
    total = 0
    with zipfile.ZipFile(archive, "w", zipfile.ZIP_DEFLATED) as bundle:
        for index, upload in enumerate(files):
            raw = upload.file.read(25 * 1024**2 + 1)
            total += len(raw)
            if len(raw) > 25 * 1024**2 or total > 512 * 1024**2:
                raise HTTPException(413, "Limit: 25 MiB per image, 512 MiB per set")
            try:
                with Image.open(io.BytesIO(raw)) as image:
                    if min(image.size) < 512 or image.width * image.height > 24_000_000:
                        raise ValueError
                    image = ImageOps.exif_transpose(image).convert("RGB")
                    output = io.BytesIO()
                    if preserve_png:
                        image.save(output, "PNG")
                    else:
                        image.save(output, "JPEG", quality=95)
            except (OSError, ValueError, Image.DecompressionBombError):
                raise HTTPException(422, f"Invalid image at index {index}") from None
            content = output.getvalue()
            image_hash = hashlib.sha256(content).hexdigest()
            if image_hash in hashes:
                continue
            hashes.add(image_hash)
            extension = "png" if preserve_png else "jpg"
            info = zipfile.ZipInfo(f"{image_hash}.{extension}")
            info.compress_type = zipfile.ZIP_DEFLATED
            bundle.writestr(info, content)
    if preserve_png and len(hashes) != len(ANGLES):
        raise HTTPException(422, "重建需要四张不同视角的图。")
    if len(hashes) < 3:
        raise HTTPException(422, "At least 3 distinct images are required")
    payload = archive.getvalue()
    digest = hashlib.sha256("\n".join(sorted(hashes)).encode()).hexdigest()
    inputs = ROOT / "reconstruction-inputs"
    inputs.mkdir(exist_ok=True)
    path = inputs / f"{digest}.zip"
    with tempfile.NamedTemporaryFile(dir=inputs, delete=False) as tmp:
        tmp.write(payload)
        temporary = Path(tmp.name)
    temporary.replace(path)
    charge_ref = ref or f"recon:{digest}"
    owner = client_id or "anonymous"
    charge_state = billing.reserve(owner, charge_ref, reason="reconstruct")
    try:
        return store.submit(f"{kind}:{digest}", client_id=owner)
    except BaseException:
        # Only undo the reservation this request made; an already-paid batch
        # must stay paid if queue insertion fails.
        if charge_state == "charged":
            billing.release(charge_ref)
        raise


class GeneratedViewsRequest(BaseModel):
    prompt: str = Field(min_length=1, max_length=1000)


@app.post("/api/generated-views", status_code=201)
def generate_views(request: GeneratedViewsRequest, http_request: Request):
    prompt = request.prompt.strip()
    if not prompt:
        raise HTTPException(422, "请输入场景或物体的描述。")
    client_id = billing_client(http_request)
    batch = uuid4()
    ref = f"views:{batch.hex}"
    # Charge before spending an image-API call; refund below if generation
    # fails so a broken provider never costs the customer a credit.
    billing.reserve(client_id, ref, reason="views")
    try:
        return _generate_views(prompt, batch)
    except BaseException:
        billing.release(ref)
        raise


def _generate_views(prompt: str, batch: UUID):
    openai_key = os.environ.get("OPENAI_API_KEY", "").strip()
    gemini_key = os.environ.get("GEMINI_API_KEY", "").strip() or os.environ.get("GOOGLE_API_KEY", "").strip()
    provider = os.environ.get("SF_IMAGE_PROVIDER", "auto").strip().lower()
    gateway_path = Path(os.environ.get("SF_IMAGE_GATEWAY_CONFIG") or
                        Path.home() / ".agents/skills/generate-image/client-config.json")
    if provider == "auto":
        if openai_key:
            provider = "openai"
        elif gemini_key:
            provider = "gemini"
        else:
            provider = "gateway" if gateway_path.is_file() else "openai"
            if provider == "gateway" and os.environ.get("SF_REMOTE_PASSWORD"):
                try:
                    if not gateway_reachable(GatewayConfig.load(gateway_path)):
                        provider = "ssh"
                except (OSError, ValueError, TypeError, KeyError):
                    provider = "ssh"

    gateway = None
    if provider == "ssh":
        key, model = "", ""
    elif provider == "gateway":
        try:
            gateway = GatewayConfig.load(gateway_path)
        except (OSError, ValueError, TypeError, KeyError):
            raise HTTPException(503, "无法读取远程图片网关配置或 CA 证书。") from None
        key, model = "", ""
    elif provider in ("gemini", "openai"):
        if provider == "gemini":
            key, default_model, credential = gemini_key, "gemini-3.1-flash-image", "GEMINI_API_KEY"
        else:
            key, default_model, credential = openai_key, "gpt-image-2", "OPENAI_API_KEY"
        if not key:
            raise HTTPException(503, f"图像生成服务尚未配置 {credential}。")
        model = os.environ.get("SF_IMAGE_MODEL", "").strip() or default_model
        if not re.fullmatch(r"[a-zA-Z0-9_.-]+", model):
            raise HTTPException(503, "SF_IMAGE_MODEL 格式无效。")
    else:
        raise HTTPException(503, "SF_IMAGE_PROVIDER 应设为 openai、gemini、gateway、ssh 或 auto。")
    if provider == "ssh":
        try:
            ssh_views(prompt, ROOT / "generated-views", batch)
        except ImageGenerationError as exc:
            raise HTTPException(502, str(exc)) from None
    else:
        try:
            batch = create_views(prompt, ROOT / "generated-views", key, model,
                                 provider=provider, gateway=gateway, batch=batch)
        except ImageGenerationError as exc:
            if provider != "ssh" and os.environ.get("SF_REMOTE_PASSWORD"):
                try:
                    ssh_views(prompt, ROOT / "generated-views", batch)
                except ImageGenerationError as ssh_exc:
                    raise HTTPException(502, str(ssh_exc)) from None
            else:
                raise HTTPException(502, str(exc)) from None
    return view_batch(batch)


def view_batch(batch: UUID):
    return {"id": batch.hex, "views": [
        {"angle": angle, "url": f"/api/generated-views/{batch.hex}/{angle}.png"}
        for angle, _ in ANGLES
    ]}


@app.post("/api/generated-views/import-sheet", status_code=201)
def import_view_sheet(sheet: UploadFile = File(...)):
    raw = sheet.file.read(25 * 1024**2 + 1)
    if len(raw) > 25 * 1024**2:
        raise HTTPException(413, "四视角图集上限为 25 MiB。")
    try:
        batch = save_views(ROOT / "generated-views", split_contact_sheet(raw))
    except ImageGenerationError as exc:
        raise HTTPException(422, str(exc)) from exc
    except (OSError, ValueError, Image.DecompressionBombError) as exc:
        raise HTTPException(422, "无法读取四视角图集。") from exc
    return view_batch(batch)


def generated_view_path(batch: UUID, angle: str) -> Path:
    if angle not in {name for name, _ in ANGLES}:
        raise HTTPException(404, "视图不存在。")
    path = ROOT / "generated-views" / batch.hex / f"{angle}.png"
    if not path.is_file():
        raise HTTPException(404, "视图不存在。")
    return path


@app.get("/api/generated-views/{batch}/{angle}.png")
def get_generated_view(batch: UUID, angle: str):
    return FileResponse(generated_view_path(batch, angle), media_type="image/png")


@app.post("/api/generated-views/{batch}/reconstruct", status_code=202)
def reconstruct_generated_views(batch: UUID, http_request: Request):
    from contextlib import ExitStack

    paths = [generated_view_path(batch, angle) for angle, _ in ANGLES]
    views = [path.read_bytes() for path in paths]
    report = parallax_report(views)
    # Real multi-view captures measured 41-88 mean abs difference on this
    # metric; diffusion edits of one frame measured 2-7. Reject the latter
    # instead of queueing a job that is guaranteed to fail at camera mapping.
    if report["maxMeanAbsDiff"] < 12.0 and report["maxChangedPercent"] < 20.0:
        raise HTTPException(422, _no_parallax_message(report))
    with ExitStack() as stack:
        files = [UploadFile(file=stack.enter_context(path.open("rb")), filename=path.name)
                 for path in paths]
        # A generated batch was charged when the views were created, so this
        # ref resolves to "already" and the reconstruction is free. An
        # imported sheet is charged here for the first time.
        return archive_reconstruction(
            files,
            preserve_png=True,
            client_id=billing_client(http_request),
            ref=f"views:{batch.hex}",
        )


@app.post("/api/seva-views/{run_id}/reconstruct", status_code=202)
def reconstruct_seva_run(run_id: str, http_request: Request):
    """Queue reconstruction for a full multi-view run (not the 4-view sheet).

    These frames come from one camera trajectory, so the parallax gate that
    guards the 4-view path does not apply: it measures whether independently
    edited images differ at all, which is not the failure mode here. Camera
    recovery is still verified downstream by the pipeline's registration gate.
    """
    from contextlib import ExitStack

    from app.seva_views import frame_paths

    paths = frame_paths(run_id)
    with ExitStack() as stack:
        files = [UploadFile(file=stack.enter_context(path.open("rb")), filename=path.name)
                 for path in paths]
        return archive_reconstruction(files, client_id=billing_client(http_request))


@app.get("/api/jobs/{job_id}")
def status(job_id: str):
    row = store.get(job_id)
    if row is None:
        raise HTTPException(404, "Job not found")
    if row["status"] == "failed" and row.get("error", ""):
        log_path = ROOT / "outputs" / job_id / "inference.log"
        try:
            log_text = log_path.read_text(encoding="utf-8", errors="replace") if log_path.is_file() else ""
        except OSError:
            log_text = ""
        manifest_path = ROOT / "outputs" / job_id / "manifest.json"
        stage = ""
        try:
            stage = json.loads(manifest_path.read_text(encoding="utf-8")).get("stage", "")
        except (OSError, ValueError):
            pass
        # Only rewrite the error when the failure really happened at that
        # stage: a strict-mapping attempt can log "No good initial image pair"
        # and still succeed, so the log text alone is not enough.
        if stage == "mapping" and (
                "No good initial image pair" in log_text or "failed to create sparse model" in log_text):
            row["error"] = (
                "COLMAP 找不到可初始化的相机对：这四张图没有足够的真实视差/视角变化，"
                "无法建立共同 3D 相机解。需要相机实际绕主体移动拍摄的不同视角；"
                "同一正面图的轻微变体不能重建成 3D。"
            )
        elif stage == "densify" and "dense fusion produced 0 points" in log_text:
            row["error"] = (
                "相机校准成功了，但 OpenMVS 稠密融合出 0 个点：四张图的深度图互相矛盾，"
                "说明它们不是同一个真实三维场景的多机位照片。提示词无法解决这个问题；"
                "要么改用真实拍摄的照片，要么换单图/多视图生成式 3D 模型。"
            )
        elif stage == "reconstruct" and "Points inserted 0" in log_text:
            row["error"] = (
                "相机校准成功了，但稠密重建没有产生任何点，网格阶段直接崩溃。"
                "四张生成图的深度图互相矛盾，不是同一个真实三维场景的多机位照片。"
                "提示词无法解决这个问题；要么改用真实拍摄的照片，要么换单图/多视图生成式 3D 模型。"
            )
    return row


@app.get("/api/jobs/{job_id}/log")
def job_log(job_id: str, tail: int = 400, download: bool = False):
    """Return the mirrored remote pipeline log for debugging in the UI."""
    row = store.get(job_id)
    if row is None:
        raise HTTPException(404, "Job not found")
    path = ROOT / "outputs" / job_id / "inference.log"
    if not path.is_file():
        return {"job": job_id, "status": row["status"], "text": "", "bytes": 0, "updated": None}
    try:
        text = path.read_text(encoding="utf-8", errors="replace")
        stat = path.stat()
    except OSError as exc:
        raise HTTPException(503, f"Log not readable: {exc}") from exc
    lines = text.splitlines()
    keep = max(1, min(int(tail), 20000))
    body = "\n".join(lines[-keep:])
    if download:
        return Response(
            content=text,
            media_type="text/plain; charset=utf-8",
            headers={"Content-Disposition": f'attachment; filename="{job_id}.log"'},
        )
    return {
        "job": job_id,
        "status": row["status"],
        "text": body,
        "lines": len(lines),
        "bytes": len(text),
        "truncated": len(lines) > keep,
        "updated": stat.st_mtime,
    }


@app.post("/api/jobs/{job_id}/cancel")
def cancel(job_id: str):
    status(job_id)
    if not store.cancel_queued(job_id):
        raise HTTPException(409, "Only queued jobs can currently be canceled")
    return {"status": "canceled"}


def _no_parallax_message(report: dict) -> str:
    return (
        "这组图几乎没有真实视差（最大平均像素差 "
        f"{report['maxMeanAbsDiff']:.1f}/255，差异像素 {report['maxChangedPercent']:.0f}%），"
        "COLMAP 无法求解相机，任务会在相机校准阶段失败、永远到不了 OpenMVS。"
        "请改用真实拍摄的照片：相机绕主体移动，相邻画面保持 60% 以上重叠。"
    )


def _input_parallax(input_path: Path) -> dict | None:
    """Sample up to 8 photos from an input zip and measure inter-frame difference."""
    if not input_path.is_file():
        return None
    try:
        with zipfile.ZipFile(input_path) as archive:
            names = [n for n in archive.namelist()
                     if n.lower().endswith((".jpg", ".jpeg", ".png", ".webp"))]
            if len(names) < 4:
                return None
            step = max(1, len(names) // 8)
            views = []
            for name in names[::step][:8]:
                if archive.getinfo(name).file_size > 12 * 1024**2:
                    continue
                views.append(archive.read(name))
    except (OSError, zipfile.BadZipFile):
        return None
    if len(views) < 4:
        return None
    return parallax_report(views)


@app.post("/api/jobs/{job_id}/rebuild", status_code=202)
def rebuild(job_id: str):
    source = store.get(job_id)
    if source is None:
        raise HTTPException(404, "Job not found")
    base_key = source["request_key"].split(":rebuild:", 1)[0]
    try:
        kind, digest = base_key.split(":", 1)
    except ValueError:
        raise HTTPException(409, "Job input cannot be rebuilt") from None
    if kind in {"mvs-v1", local_reconstruction.LOCAL_KIND}:
        input_path = ROOT / "reconstruction-inputs" / f"{digest}.zip"
    elif kind in {"seva-mvs-v1", "seva-views-v1"}:
        input_path = ROOT / "inputs" / f"{digest}.png"
    elif kind == "triposr-v1":
        raise HTTPException(
            409,
            "TripoSR rebuild is disabled; rebuild a COLMAP + OpenMVS task",
        )
    else:
        raise HTTPException(409, "Job type cannot be rebuilt")
    if not input_path.is_file() and not source.get("remote_workspace"):
        raise HTTPException(409, "Original input is no longer available")
    report = _input_parallax(input_path) if kind == "mvs-v1" else None
    if report and report["maxMeanAbsDiff"] < 12.0 and report["maxChangedPercent"] < 20.0:
        raise HTTPException(422, _no_parallax_message(report))
    try:
        return store.rebuild(job_id)
    except ValueError as exc:
        raise HTTPException(409, str(exc)) from None


class OrderRequest(BaseModel):
    plan: str = Field(min_length=1, max_length=40)


@app.get("/api/billing/plans")
def billing_plans():
    provider = payments.provider_name()
    return {
        "enforce": payments.enforced(),
        "provider": provider,
        "mock": provider == "mock",
        "currency": payments.currency(),
        "trialCredits": payments.trial_credits(),
        "plans": payments.plan_catalog(),
        "configured": {
            "alipay": payments.alipay_configured(),
            "stripe": payments.stripe_configured(),
        },
    }


@app.get("/api/billing/me")
def billing_me(http_request: Request):
    return billing.snapshot(billing_client(http_request))


@app.post("/api/orders", status_code=201)
def create_order(body: OrderRequest, http_request: Request):
    order = payments.create_order(store, billing_client(http_request), body.plan)
    return payments.public_order(order)


def _owned_order(order_id: str, http_request: Request) -> dict:
    order = store.get_order(order_id)
    if order is None or order["client_id"] != billing_client(http_request):
        raise HTTPException(404, "Order not found")
    return order


@app.get("/api/orders/{order_id}")
def get_order(order_id: str, http_request: Request):
    _owned_order(order_id, http_request)
    billing.expire_stale()
    return payments.public_order(store.get_order(order_id))


@app.post("/api/orders/{order_id}/mock-pay")
def mock_pay(order_id: str, http_request: Request):
    """Local settlement for demos. Only exists while the mock provider is active."""
    if payments.provider_name() != "mock" or not payments.mock_allowed():
        raise HTTPException(404, "Mock payment is not enabled")
    order = _owned_order(order_id, http_request)
    billing.expire_stale()
    order = store.get_order(order_id)
    if order["status"] == "pending" and order["expires_at"] < time.time():
        store.set_order_status(order_id, "expired")
        raise HTTPException(409, "订单已过期，请重新下单。")
    if order["status"] == "failed":
        raise HTTPException(409, "该订单已失败，请重新下单。")
    store.mark_order_paid(order_id, f"mock-{uuid4().hex[:12]}")
    return {
        "order": payments.public_order(store.get_order(order_id)),
        "credits": store.balance(order["client_id"]),
    }


@app.post("/api/payments/alipay/notify")
async def alipay_notify(http_request: Request):
    form = await http_request.form()
    ok, reply = payments.alipay_notify(billing, {key: str(value) for key, value in form.items()})
    return PlainTextResponse(reply, status_code=200 if ok else 400)


@app.post("/api/payments/stripe/webhook")
async def stripe_checkout_webhook(http_request: Request):
    payload = await http_request.body()
    ok, reply = payments.stripe_webhook(
        billing, payload, http_request.headers.get("stripe-signature", "")
    )
    if not ok:
        raise HTTPException(400, reply)
    return {"received": True}


@app.get("/{path:path}")
def spa_fallback(path: str):
    """Serve the SPA for client-side routes so a page refresh does not 404."""
    if path.startswith(("api/", "web/", "assets/", "kits/", "vendor/")):
        raise HTTPException(404, "Not Found")
    if "." in path.rsplit("/", 1)[-1]:
        raise HTTPException(404, "Not Found")
    index = DIST / "index.html" if (DIST / "index.html").is_file() else WEB / "index.html"
    return FileResponse(index, headers={"Cache-Control": "no-store, must-revalidate"})
