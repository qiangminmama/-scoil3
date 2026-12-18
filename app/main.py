import hashlib
import hmac
import io
import json
import logging
import os
import time
import re
import shlex
import zipfile
import tempfile
from contextlib import asynccontextmanager
from pathlib import Path
from typing import Annotated
from uuid import UUID, uuid4

from fastapi import FastAPI, File, Form, Header, HTTPException, Request, UploadFile
from pydantic import BaseModel, Field
from fastapi.responses import FileResponse, JSONResponse, RedirectResponse, StreamingResponse
from fastapi.staticfiles import StaticFiles
from PIL import Image, ImageOps

try:  # iPhone photos arrive as HEIC, which Pillow does not decode by itself.
    from pillow_heif import register_heif_opener

    register_heif_opener()
except ImportError:  # optional outside the container image
    pass

try:  # Some editors export JPEG XL while keeping a .png name.
    import pillow_jxl  # noqa: F401  (registers the JXL opener on import)
except ImportError:  # optional outside the container image
    pass

from app.generated_views import (
    ANGLES,
    GatewayConfig,
    ImageGenerationError,
    create_views,
    gateway_reachable,
    ssh_views,
)
from app.store import Store
from app import auth, payments
from app.billing_routes import build_billing_router, install_error_handlers
from app.admin_routes import build_admin_router
from app.remote import RemoteError
from app.local_world import router as local_worlds_router
from industrial_cad.models import BracketParameters
from industrial_cad.models import DesignInstruction, DesignSession, feature_tree
from industrial_cad.model_client import edit_with_model
from industrial_cad.sessions import DesignSessions
from industrial_cad.service import generate_bracket, generate_sketch_document, remote_file
from industrial_cad.sketch_recognition import create_envelope_document, recognize_sketch

ROOT = Path(os.environ.get("SF_DATA_DIR", Path(__file__).resolve().parents[1] / "data"))
store = Store(ROOT)
billing = payments.Billing(store)


def _client_id(request: Request, header: str | None) -> str:
    """Credit identity: the signed-in account, else the browser's X-SF-Client."""
    user = auth.user_from_token(store, request.cookies.get(auth.SESSION_COOKIE))
    if user is not None:
        return f"user:{user['id']}"
    if payments.enforced():
        # Formal credit model: jobs belong to an account, so generation requires
        # sign-in. Anonymous visitors can browse and buy first; their credits are
        # merged into the account on sign-in.
        raise HTTPException(401, "请先登录后再生成。")
    value = (header or "").strip()
    if not re.fullmatch(r"[A-Za-z0-9-]{8,64}", value):
        raise HTTPException(400, "缺少有效的 X-SF-Client 标识。")
    return value


def _require_signin(request: Request) -> None:
    """Gate job creation before any upload is processed when billing is on."""
    if not payments.enforced():
        return
    user = auth.user_from_token(store, request.cookies.get(auth.SESSION_COOKIE))
    if user is None:
        raise HTTPException(401, "请先登录后再生成。")
    if payments.require_email_verify() and not user.get("email_verified"):
        raise HTTPException(403, "请先验证邮箱后再生成。")


def _reused_marker(job, started: float):
    """Flag a job row that already existed for this exact input."""
    if job is None:
        return job
    try:
        if float(job.get("created") or 0) + 1.0 < started:
            job = dict(job)
            job["reused"] = True
    except (TypeError, ValueError):
        pass
    return job


def _charge_job(client_id: str, kind: str, digest: str) -> str:
    """Charge one credit per input; retries of a finished input stay free."""
    if store.completed_input(kind, digest):
        return "already"
    return billing.reserve(client_id, payments.build_ref(client_id, kind, digest))

# Optional direct delivery: the GPU host serves large GLBs itself (signed URLs),
# so browsers skip the Hong Kong relay.
ASSET_BASE = os.environ.get("SF_ASSET_BASE", "").strip().rstrip("/")
ASSET_SECRET = os.environ.get("SF_ASSET_SECRET", "").strip()
ASSET_TTL = int(os.environ.get("SF_ASSET_TTL", "3600") or 3600)


def direct_asset_url(job_id: str, name: str) -> str | None:
    if not ASSET_BASE or len(ASSET_SECRET) < 16:
        return None
    expires = int(time.time()) + ASSET_TTL
    digest = hmac.new(ASSET_SECRET.encode(), f"{job_id}/{name}:{expires}".encode(),
                      hashlib.sha256).hexdigest()[:32]
    return f"{ASSET_BASE}/f/{job_id}/{name}?exp={expires}&sig={digest}"
design_sessions = DesignSessions(ROOT)


@asynccontextmanager
async def lifespan(_: FastAPI):
    yield


app = FastAPI(title="SpatialForge Rebuild", version="0.1.0", lifespan=lifespan)
app.include_router(local_worlds_router)  # self-hosted reconstructions: /api/local-worlds/*
app.include_router(build_billing_router(store))  # credits, orders, payment callbacks
app.include_router(build_admin_router(store))  # admin panel: plans, quality, gallery
install_error_handlers(app)  # BillingError / AuthError -> JSON {"detail": ...}


@app.middleware("http")
async def api_responses_are_private(request, call_next):
    """JSON API responses are user/job data; never let a shared cache store them."""
    response = await call_next(request)
    content_type = response.headers.get("content-type", "")
    if (
        request.url.path.startswith("/api/")
        and content_type.startswith("application/json")
        and "cache-control" not in response.headers
    ):
        response.headers["Cache-Control"] = "no-store"
    return response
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


_INTERNAL_PATH = re.compile(r"(?:/root|/home|/opt|/data|[A-Za-z]:\\)[^\s'\"<>]*")


def public_job(row) -> dict:
    """Strip infrastructure identifiers before a job leaves the API.

    The job list is public, but remote workspace paths, client identifiers and
    absolute paths inside error strings are not part of the product surface.
    """
    job = dict(row)
    job.pop("remote_workspace", None)
    job.pop("client_id", None)
    error = job.get("error")
    if isinstance(error, str):
        job["error"] = _INTERNAL_PATH.sub("<internal>", error)
    return job


@app.get("/api/jobs")
def jobs():
    return [public_job(row) for row in store.list_jobs(30)]


def _asset_name(row) -> str:
    if (row.get("request_key") or "").startswith("rig-v1:"):
        return "rigged.glb"
    return "mesh.glb"


def completed_mesh(job_id: str):
    row = store.get(job_id)
    if row is None:
        raise HTTPException(404, "Job not found")
    if row["status"] != "completed":
        raise HTTPException(409, "Mesh generation is not complete")
    return row, ROOT / "outputs" / job_id / _asset_name(row)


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
    if row["request_key"].startswith(("mvs-v1:", "pixal-v1:", "pixal-mv-v1:", "pixal-auto-v1:")):
        remote_path = f"{workspace}/mvs/mesh.glb"
    elif row["request_key"].startswith("triposr-v1:"):
        remote_path = f"{workspace}/output/0/mesh.glb"
    else:
        raise HTTPException(404, "Remote mesh path is unknown")
    local_path = ROOT / "outputs" / job_id / "mesh.glb"
    local_path.parent.mkdir(parents=True, exist_ok=True)
    try:
        remote = Remote()
        size = remote.file_size(remote_path)
        # Pull once over the same tested SSH transport and serve the cached GLB.
        # The old Windows-only pscp path could never work inside the Linux
        # backend container, leaving every mesh stuck at "pulling".
        if not (local_path.is_file() and _glb_intact(local_path)):
            remote.download(remote_path, local_path)
        if local_path.is_file() and _glb_intact(local_path):
            return FileResponse(
                local_path,
                media_type="model/gltf-binary",
                filename=f"SpatialForge-{job_id}.glb",
                headers={"Cache-Control": "private, no-cache"},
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
def mesh(job_id: str, remote: bool = False, lod: int = 0):
    early = store.get(job_id)
    if early is not None and early["status"] == "running" and lod == 0             and early.get("remote_workspace")             and not (early.get("request_key") or "").startswith("rig-v1:"):
        # ComfyUI writes mesh.glb before the worker builds LODs/projections.
        # With direct assets the browser can show it while post-processing
        # continues, so the model appears without waiting for that phase.
        direct = direct_asset_url(job_id, "mesh.glb")
        if direct:
            return RedirectResponse(direct, status_code=302)
    row, path = completed_mesh(job_id)
    if remote:
        return remote_mesh_response(job_id, "inline")
    if row.get("remote_workspace"):
        name = _asset_name(row)
        direct = direct_asset_url(job_id, "preview.glb" if lod > 0 and name == "mesh.glb" else name)
        if direct:
            return RedirectResponse(direct, status_code=302)
    # `worker/build_lods.py` writes preview.glb (~80k faces) and lod1.glb
    # (~20k faces) next to the full mesh. Viewers ask for ?lod=1; fall back to
    # the full mesh when the LOD has not been built or is truncated.
    if lod > 0:
        names = ("preview.glb", "lod1.glb") if lod == 1 else ("lod1.glb", "preview.glb")
        for name in names:
            candidate = path.with_name(name)
            if candidate.is_file() and _glb_intact(candidate):
                return FileResponse(
                    candidate,
                    media_type="model/gltf-binary",
                    filename=f"{job_id}-lod{lod}.glb",
                    # LODs are re-baked in place; revalidate each load so a
                    # refreshed page never shows the previous downgrade.
                    headers={"Cache-Control": "private, no-cache"},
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
                headers={"Cache-Control": "private, no-cache"},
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
        direct = direct_asset_url(job_id, "mesh.glb")
        if direct:
            return RedirectResponse(direct, status_code=302)
        return remote_mesh_response(job_id, "attachment")
    if path.is_file():
        if not _glb_intact(path):
            path.unlink()
        else:
            return FileResponse(
                path,
                media_type="model/gltf-binary",
                filename=f"SpatialForge-{job_id}.glb",
            )
    raise HTTPException(404, "Completed mesh is not available")


@app.get("/api/jobs/{job_id}/mesh-projected")
def mesh_projected(job_id: str, lod: int = 0):
    """The same mesh with the input photo re-projected onto its base colour."""
    row = store.get(job_id)
    if row is None:
        raise HTTPException(404, "Job not found")
    if row["status"] != "completed":
        raise HTTPException(404, "Projected mesh is not available")
    if row.get("remote_workspace"):
        direct = direct_asset_url(
            job_id, "mesh-projected-lod1.glb" if lod > 0 else "mesh-projected.glb")
        if direct:
            return RedirectResponse(direct, status_code=302)
    path = ROOT / "outputs" / job_id / "mesh-projected.glb"
    if not path.is_file():
        raise HTTPException(404, "Projected mesh is not available")
    if lod > 0:
        for name in ("mesh-projected-lod1.glb", "mesh-projected-preview.glb"):
            candidate = path.with_name(name)
            if candidate.is_file():
                return FileResponse(
                    candidate,
                    media_type="model/gltf-binary",
                    filename=f"{job_id}-projected-lod{lod}.glb",
                    headers={"Cache-Control": "private, no-cache"},
                )
    return FileResponse(
        path,
        media_type="model/gltf-binary",
        filename=f"{job_id}-projected.glb",
        headers={"Cache-Control": "private, no-cache"},
    )


@app.get("/api/jobs/{job_id}/mesh-smart")
def mesh_smart(job_id: str):
    """Smart Mesh: clean low-poly quad retopology with baked PBR maps."""
    row = store.get(job_id)
    if row is None:
        raise HTTPException(404, "Job not found")
    if row["status"] != "completed":
        raise HTTPException(404, "Smart mesh is not available")
    if row.get("remote_workspace"):
        direct = direct_asset_url(job_id, "smart.glb")
        if direct:
            return RedirectResponse(direct, status_code=302)
    path = ROOT / "outputs" / job_id / "smart.glb"
    if path.is_file():
        return FileResponse(
            path,
            media_type="model/gltf-binary",
            filename=f"{job_id}-smart.glb",
            headers={"Cache-Control": "private, no-cache"},
        )
    raise HTTPException(404, "Smart mesh is not available")


@app.get("/api/jobs/{job_id}/mesh.png")
def mesh_texture(job_id: str):
    row = store.get(job_id)
    if row is None or row["status"] != "completed":
        raise HTTPException(404, "Texture is not available")
    if row.get("remote_workspace"):
        direct = direct_asset_url(job_id, "thumb.png")
        if direct:
            return RedirectResponse(direct, status_code=302)
    for name in ("thumb.png", "mesh.png"):
        path = ROOT / "outputs" / job_id / name
        if path.is_file():
            return FileResponse(path, media_type="image/png")
    raise HTTPException(404, "Texture is not available")


@app.get("/api/health")
def health():
    return {"status": "ok", "inference": "remote-only"}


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


SCENE_CONTRACT = """你是 SpatialForge 的 3D 场景导演,根据用户提示词与当前场景状态输出 JSON。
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
    """Prompt → scene operations. Tries the self-hosted Qwen agent over SSH and
    returns ok:false when it is unreachable — the client then falls back to its
    local rule parser, never blocks. No third-party API is called."""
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
def submit(
    request: Request,
    file: Annotated[UploadFile, File()],
    x_sf_client: str | None = Header(default=None, alias="X-SF-Client"),
):
    _require_signin(request)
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
    client_id = _client_id(request, x_sf_client)
    _charge_job(client_id, "triposr-v1", digest)
    return store.submit(f"triposr-v1:{digest}", client_id)


@app.post("/api/reconstruction-jobs", status_code=202)
def submit_reconstruction(
    request: Request,
    files: list[UploadFile] = File(...),
    x_sf_client: str | None = Header(default=None, alias="X-SF-Client"),
):
    _require_signin(request)
    return archive_reconstruction(files, client_id=_client_id(request, x_sf_client))


def archive_reconstruction(files: list[UploadFile], *, preserve_png: bool = False,
                           client_id: str | None = None):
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
    if client_id:
        _charge_job(client_id, "mvs-v1", digest)
    return store.submit(f"mvs-v1:{digest}", client_id)


class GeneratedViewsRequest(BaseModel):
    prompt: str = Field(min_length=1, max_length=1000)


@app.post("/api/generated-views", status_code=201)
def generate_views(request: GeneratedViewsRequest):
    prompt = request.prompt.strip()
    if not prompt:
        raise HTTPException(422, "请输入场景或物体的描述。")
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
        raise HTTPException(503, "SF_IMAGE_PROVIDER 应设为 openai、gemini、gateway 或 auto。")
    if provider == "ssh":
        batch = uuid4()
        try:
            ssh_views(prompt, ROOT / "generated-views", batch)
        except ImageGenerationError as exc:
            raise HTTPException(502, str(exc)) from None
    else:
        try:
            batch = create_views(prompt, ROOT / "generated-views", key, model,
                                 provider=provider, gateway=gateway)
        except ImageGenerationError as exc:
            if os.environ.get("SF_REMOTE_PASSWORD"):
                batch = uuid4()
                try:
                    ssh_views(prompt, ROOT / "generated-views", batch)
                except ImageGenerationError as ssh_exc:
                    raise HTTPException(502, str(ssh_exc)) from None
            else:
                raise HTTPException(502, str(exc)) from None
    return {"id": batch.hex, "views": [
        {"angle": angle, "url": f"/api/generated-views/{batch.hex}/{angle}.png"}
        for angle, _ in ANGLES
    ]}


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
def reconstruct_generated_views(
    batch: UUID,
    request: Request,
    x_sf_client: str | None = Header(default=None, alias="X-SF-Client"),
):
    from contextlib import ExitStack

    paths = [generated_view_path(batch, angle) for angle, _ in ANGLES]
    with ExitStack() as stack:
        files = [UploadFile(file=stack.enter_context(path.open("rb")), filename=path.name)
                 for path in paths]
        return archive_reconstruction(files, preserve_png=True,
                                      client_id=_client_id(request, x_sf_client))


@app.get("/api/jobs/{job_id}")
def status(job_id: str):
    row = store.get(job_id)
    if row is None:
        raise HTTPException(404, "Job not found")
    return public_job(row)


@app.get("/api/jobs/{job_id}/log")
def job_log(job_id: str, tail: int = 400, download: bool = False):
    """Remote execution log. The runner refreshes this file on every poll."""
    row = store.get(job_id)
    if row is None:
        raise HTTPException(404, "Job not found")
    path = ROOT / "outputs" / job_id / "inference.log"
    if download and path.is_file():
        return FileResponse(
            path,
            media_type="text/plain; charset=utf-8",
            filename=f"job-{job_id}.log",
        )
    if not path.is_file():
        return {"job": job_id, "status": row["status"], "text": "", "lines": 0, "bytes": 0}
    text = path.read_text(encoding="utf-8", errors="replace")
    all_lines = text.splitlines()
    count = max(1, min(tail, 5000))
    shown = all_lines[-count:]
    return {
        "job": job_id,
        "status": row["status"],
        "text": "\n".join(shown),
        "lines": len(shown),
        "bytes": len(text.encode("utf-8")),
        "truncated": len(shown) < len(all_lines),
        "updated": row["updated"],
    }


@app.post("/api/jobs/{job_id}/cancel")
def cancel(job_id: str):
    row = store.get(job_id)
    if row is None:
        raise HTTPException(404, "Job not found")
    if not store.cancel_queued(job_id):
        raise HTTPException(409, "Only queued jobs can currently be canceled")
    client = row.get("client_id")
    if client:
        kind, payload = row["request_key"].split(":", 1)
        digest = payload.split(":rebuild:", 1)[0].split(":", 1)[0]
        if not store.completed_input(kind, digest):
            billing.release(payments.build_ref(client, kind, digest))
    return {"status": "canceled"}


@app.post("/api/jobs/{job_id}/rig", status_code=202)
def rig(job_id: str, request: Request,
        x_sf_client: str | None = Header(default=None, alias="X-SF-Client")):
    """Auto-rig a finished model with UniRig and attach preset animations."""
    _require_signin(request)
    client_id = _client_id(request, x_sf_client)
    source = store.get(job_id)
    if source is None:
        raise HTTPException(404, "Job not found")
    kind = source["request_key"].split(":", 1)[0]
    if kind not in ("pixal-v1", "pixal-mv-v1", "pixal-auto-v1", "mvs-v1", "triposr-v1"):
        raise HTTPException(409, "该任务类型不支持自动绑定骨骼。")
    if source["status"] != "completed":
        raise HTTPException(409, "模型生成完成后才能自动绑定骨骼。")
    _charge_job(client_id, "rig-v1", job_id)
    started = time.time()
    return _reused_marker(store.submit(f"rig-v1:{job_id}", client_id), started)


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
    if kind == "mvs-v1":
        input_path = ROOT / "reconstruction-inputs" / f"{digest}.zip"
    elif kind in ("pixal-v1", "pixal-mv-v1", "pixal-auto-v1"):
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
    try:
        return store.rebuild(job_id)
    except ValueError as exc:
        raise HTTPException(409, str(exc)) from None

def _sniff_image(raw: bytes) -> str:
    """Name the container from its magic bytes so upload errors are diagnosable."""
    if raw[:2] == b"\xff\x0a" or raw[:12] == b"\x00\x00\x00\x0cJXL \x0d\x0a\x87\x0a":
        return "JPEG XL"
    if raw[:3] == b"\xff\xd8\xff":
        return "JPEG"
    if raw[:8] == b"\x89PNG\r\n\x1a\n":
        return "PNG"
    if raw[:4] == b"RIFF" and raw[8:12] == b"WEBP":
        return "WEBP"
    if raw[4:8] == b"ftyp":
        brand = raw[8:12]
        if brand in (b"heic", b"heix", b"hevc", b"heim", b"heis", b"mif1", b"msf1"):
            return "HEIC"
        if brand in (b"avif", b"avis"):
            return "AVIF"
    if raw[:4] in (b"II*\x00", b"MM\x00*"):
        return "TIFF"
    if raw[:6] in (b"GIF87a", b"GIF89a"):
        return "GIF"
    return "UNKNOWN"


def _prepare_pixal_input(file: UploadFile) -> tuple[str, tuple[int, int]]:
    """Validate, normalise and content-address an uploaded Pixal3D input."""
    raw = file.file.read(25 * 1024**2 + 1)
    if len(raw) > 25 * 1024**2:
        raise HTTPException(413, "Maximum upload is 25 MiB")
    try:
        with Image.open(io.BytesIO(raw)) as image:
            image = ImageOps.exif_transpose(image).convert("RGB")
            width, height = image.size
            if min(width, height) < 256:
                raise HTTPException(
                    422, "图片太小：每边至少 256px，请换一张更清晰的照片。"
                )
            # Phone photos are routinely 48MP; Pixal3D downsizes internally, so
            # scale here instead of rejecting the upload.
            if width * height > 24_000_000:
                ratio = (24_000_000 / (width * height)) ** 0.5
                width = max(256, round(width * ratio))
                height = max(256, round(height * ratio))
                image = image.resize((width, height), Image.LANCZOS)
            buf = io.BytesIO()
            image.save(buf, "PNG")
    except Image.DecompressionBombError:
        raise HTTPException(422, "图片像素过大，请先缩小到 2 亿像素以内再上传。") from None
    except (OSError, ValueError) as exc:
        kind = _sniff_image(raw)
        logging.getLogger("uvicorn.error").warning(
            "pixal upload rejected: name=%r bytes=%d kind=%s head=%s err=%r",
            file.filename, len(raw), kind, raw[:16].hex(), exc,
        )
        raise HTTPException(
            422,
            f"无法识别这张图片（检测到 {kind}）：请上传 JPG / PNG / WebP / HEIC / AVIF / JPEG XL。",
        ) from None
    content = buf.getvalue()
    digest = hashlib.sha256(content).hexdigest()
    inputs = ROOT / "inputs"
    inputs.mkdir(exist_ok=True)
    target = inputs / f"{digest}.png"
    if not target.is_file():
        with tempfile.NamedTemporaryFile(dir=inputs, delete=False) as tmp:
            tmp.write(content)
            temporary = Path(tmp.name)
        temporary.replace(target)
    return digest, (width, height)


@app.post("/api/pixal-jobs", status_code=202)
def submit_pixal(
    request: Request,
    file: Annotated[UploadFile, File()],
    quality: Annotated[str, Form()] = "standard",
    x_sf_client: str | None = Header(default=None, alias="X-SF-Client"),
):
    """Single image -> ComfyUI Pixal3D, with a quality budget on the GPU host."""

    _require_signin(request)
    quality = quality if quality in {"fast", "standard", "high"} else "standard"
    digest, _ = _prepare_pixal_input(file)
    client_id = _client_id(request, x_sf_client)
    _charge_job(client_id, "pixal-v1", digest)
    started = time.time()
    return _reused_marker(store.submit(f"pixal-v1:{digest}:{quality}", client_id), started)


@app.post("/api/pixal-mv-jobs", status_code=202)
def submit_pixal_multiview(
    request: Request,
    file: Annotated[UploadFile, File()],
    quality: Annotated[str, Form()] = "standard",
    x_sf_client: str | None = Header(default=None, alias="X-SF-Client"),
):
    """1×4 turnaround sheet -> Pixal3D multiview model.

    The multiview graph slices the sheet into four equal columns, so the sheet
    must be four views side by side (about 2.4:1 landscape).
    """

    _require_signin(request)
    quality = quality if quality in {"fast", "standard", "high"} else "standard"
    digest, (width, height) = _prepare_pixal_input(file)
    if width < height * 1.8:
        raise HTTPException(
            422,
            "多视图需要 1×4 的转面图：四张同一物体的视图横向等宽排成一张，宽度约为高度的 2.4 倍。",
        )
    client_id = _client_id(request, x_sf_client)
    _charge_job(client_id, "pixal-mv-v1", digest)
    started = time.time()
    return _reused_marker(store.submit(f"pixal-mv-v1:{digest}:{quality}", client_id), started)


@app.post("/api/pixal-auto-jobs", status_code=202)
def submit_pixal_auto(
    request: Request,
    file: Annotated[UploadFile, File()],
    quality: Annotated[str, Form()] = "standard",
    x_sf_client: str | None = Header(default=None, alias="X-SF-Client"),
):
    """One photo -> SEVA turnaround sheet -> Pixal3D multiview, in one job."""

    _require_signin(request)
    quality = quality if quality in {"fast", "standard", "high"} else "standard"
    digest, _ = _prepare_pixal_input(file)
    client_id = _client_id(request, x_sf_client)
    _charge_job(client_id, "pixal-auto-v1", digest)
    started = time.time()
    return _reused_marker(store.submit(f"pixal-auto-v1:{digest}:{quality}", client_id), started)


@app.post("/api/seva-jobs", status_code=202)
def submit_seva_job(
    request: Request,
    file: Annotated[UploadFile, File()],
    quality: Annotated[str, Form()] = "standard",
    x_sf_client: str | None = Header(default=None, alias="X-SF-Client"),
):
    """Backward-compatible single-image endpoint used by the existing UI.

    The MultiView page has always posted one photo here; it now runs the
    ComfyUI Pixal3D pipeline instead of the retired SEVA service.
    """

    return submit_pixal(request=request, file=file, quality=quality,
                        x_sf_client=x_sf_client)
