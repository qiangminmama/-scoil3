"""Admin panel API: pricing plans, quality tiers, gallery curation, site flags.

Auth is a password (``SF_ADMIN_PASSWORD``) exchanged for an HMAC-signed,
HttpOnly cookie. Nothing here is reachable without that cookie, except the
public quality-hint endpoint at the bottom.
"""

from __future__ import annotations

import hashlib
import hmac
import os
import re
import shlex
import shutil
import time
from pathlib import Path
from typing import Any

from fastapi import APIRouter, Body, Depends, HTTPException, Request, Response

from app import payments, site_config
from app.store import Store

COOKIE = "sf_admin"
TTL = 7 * 24 * 3600
_INTERNAL_PATH = re.compile(r"(?:/root|/home|/opt|/data|[A-Za-z]:\\)[^\s'\"<>]*")

_login_attempts: dict[str, list[float]] = {}


def _password() -> str:
    return (os.environ.get("SF_ADMIN_PASSWORD") or "").strip()


def _secret() -> bytes:
    return hashlib.sha256(f"sf-admin:{_password()}".encode("utf-8")).digest()


def _sign(exp: int) -> str:
    return hmac.new(_secret(), f"admin:{exp}".encode(), hashlib.sha256).hexdigest()


def _make_token() -> str:
    exp = int(time.time()) + TTL
    return f"{exp}.{_sign(exp)}"


def _valid_token(token: str | None) -> bool:
    if not token or "." not in token:
        return False
    exp_text, sig = token.split(".", 1)
    try:
        exp = int(exp_text)
    except ValueError:
        return False
    if exp < time.time():
        return False
    return hmac.compare_digest(sig, _sign(exp))


def _admin_job(row: dict[str, Any]) -> dict[str, Any]:
    job = dict(row)
    job.pop("remote_workspace", None)
    job.pop("client_id", None)
    error = job.get("error")
    if isinstance(error, str):
        job["error"] = _INTERNAL_PATH.sub("<internal>", error)
    tags = [t for t in str(job.get("tags") or "").replace(",", " ").split() if t]
    job["tags"] = " ".join(tags)
    job["featured"] = "featured" in tags
    job["hidden"] = "hidden" in tags
    job["kind"] = str(job.get("request_key") or "").split(":", 1)[0]
    return job


def _retag(current: str, *, hidden: bool | None = None,
           featured: bool | None = None) -> str:
    tokens = [t for t in str(current or "").replace(",", " ").split() if t]
    if hidden is not None:
        tokens = [t for t in tokens if t != "hidden"]
        if hidden:
            tokens.append("hidden")
    if featured is not None:
        tokens = [t for t in tokens if t != "featured"]
        if featured:
            tokens.append("featured")
    return " ".join(tokens)[:200]


def build_admin_router(store: Store) -> APIRouter:
    router = APIRouter()

    def require_admin(request: Request) -> None:
        if not _password():
            raise HTTPException(503, "后台密码尚未配置（SF_ADMIN_PASSWORD）。")
        if not _valid_token(request.cookies.get(COOKIE)):
            raise HTTPException(401, "请先登录后台。")

    @router.post("/api/admin/login")
    def login(response: Response, request: Request, body: dict = Body(...)):
        expected = _password()
        if not expected:
            raise HTTPException(503, "后台密码尚未配置（SF_ADMIN_PASSWORD）。")
        key = (request.client.host if request.client else "") or "unknown"
        now = time.time()
        recent = [t for t in _login_attempts.get(key, []) if now - t < 300]
        if len(recent) >= 10:
            raise HTTPException(429, "尝试次数过多，请 5 分钟后再试。")
        supplied = str(body.get("password") or "")
        if not hmac.compare_digest(supplied.encode("utf-8"), expected.encode("utf-8")):
            recent.append(now)
            _login_attempts[key] = recent
            raise HTTPException(401, "密码不正确。")
        _login_attempts.pop(key, None)
        secure = os.environ.get("SF_PUBLIC_BASE_URL", "").startswith("https://")
        response.set_cookie(
            COOKIE, _make_token(), max_age=TTL, httponly=True,
            samesite="lax", secure=secure, path="/",
        )
        return {"ok": True}

    @router.post("/api/admin/logout")
    def logout(response: Response):
        response.delete_cookie(COOKIE, path="/")
        return {"ok": True}

    @router.get("/api/admin/me")
    def me(request: Request):
        if not _password():
            return {"ok": False, "configured": False}
        if not _valid_token(request.cookies.get(COOKIE)):
            raise HTTPException(401, "请先登录后台。")
        return {"ok": True, "configured": True}

    @router.get("/api/admin/overview", dependencies=[Depends(require_admin)])
    def overview():
        with store.connect() as conn:
            job_rows = conn.execute(
                "SELECT status, COUNT(*) AS n FROM jobs GROUP BY status"
            ).fetchall()
            users = conn.execute("SELECT COUNT(*) AS n FROM users").fetchone()["n"]
            paid = conn.execute(
                "SELECT COUNT(*) AS n, COALESCE(SUM(amount_cents), 0) AS total "
                "FROM orders WHERE status='paid'"
            ).fetchone()
            pending = conn.execute(
                "SELECT COUNT(*) AS n FROM orders WHERE status='pending'"
            ).fetchone()["n"]
            credits = conn.execute(
                "SELECT COALESCE(SUM(delta), 0) AS n FROM credit_ledger"
            ).fetchone()["n"]
        return {
            "jobs": {row["status"]: int(row["n"]) for row in job_rows},
            "users": int(users),
            "orders": {
                "paid": int(paid["n"]),
                "revenue_cents": int(paid["total"]),
                "pending": int(pending),
            },
            "credits_issued": int(credits),
            "provider": payments.provider_name(),
            "plans": site_config.get_plans(store),
            "quality": site_config.get_quality(store),
            "site": site_config.get_site(store),
        }

    @router.get("/api/admin/plans", dependencies=[Depends(require_admin)])
    def get_plans():
        return {"plans": site_config.get_plans(store)}

    @router.put("/api/admin/plans", dependencies=[Depends(require_admin)])
    def put_plans(body: dict = Body(...)):
        try:
            return {"plans": site_config.save_plans(store, body.get("plans"))}
        except (ValueError, TypeError) as exc:
            raise HTTPException(422, str(exc)) from None

    @router.get("/api/admin/quality", dependencies=[Depends(require_admin)])
    def get_quality():
        return {"quality": site_config.get_quality(store)}

    @router.put("/api/admin/quality", dependencies=[Depends(require_admin)])
    def put_quality(body: dict = Body(...)):
        try:
            return {"quality": site_config.save_quality(store, body.get("quality"))}
        except (ValueError, TypeError) as exc:
            raise HTTPException(422, str(exc)) from None

    @router.get("/api/admin/site", dependencies=[Depends(require_admin)])
    def get_site():
        return {"site": site_config.get_site(store)}

    @router.put("/api/admin/site", dependencies=[Depends(require_admin)])
    def put_site(body: dict = Body(...)):
        try:
            return {"site": site_config.save_site(store, body.get("site"))}
        except (ValueError, TypeError) as exc:
            raise HTTPException(422, str(exc)) from None

    @router.get("/api/admin/jobs", dependencies=[Depends(require_admin)])
    def admin_jobs(limit: int = 200):
        limit = max(1, min(500, limit))
        rows = store.list_jobs(limit, include_hidden=True)
        return {"jobs": [_admin_job(row) for row in rows]}

    @router.patch("/api/admin/jobs/{job_id}", dependencies=[Depends(require_admin)])
    def update_job(job_id: str, body: dict = Body(...)):
        row = store.get(job_id)
        if row is None:
            raise HTTPException(404, "Job not found")
        hidden = body.get("hidden")
        featured = body.get("featured")
        tags = _retag(
            row.get("tags") or "",
            hidden=bool(hidden) if hidden is not None else None,
            featured=bool(featured) if featured is not None else None,
        )
        store.set_tags(job_id, tags)
        return _admin_job(store.get(job_id))

    def _purge_files(row: dict[str, Any]) -> dict[str, Any]:
        """Best-effort removal of a job's local outputs and GPU workspace."""
        job_id = str(row.get("id") or "")
        result: dict[str, Any] = {"local": False, "remote": False}
        if not re.fullmatch(r"[A-Za-z0-9_-]{8,64}", job_id):
            return result
        local_root = getattr(store, "root", None)
        if local_root is not None:
            target = Path(local_root) / "outputs" / job_id
            try:
                if target.is_dir():
                    shutil.rmtree(target, ignore_errors=True)
                    result["local"] = True
            except OSError:
                pass
        workspace = row.get("remote_workspace") or f"/root/spatialforge-rebuild/jobs/{job_id}"
        if (
            os.environ.get("SF_REMOTE_HOST")
            and os.environ.get("SF_REMOTE_PASSWORD")
            and re.fullmatch(r"/root/spatialforge-rebuild/jobs/[A-Za-z0-9_-]{8,64}", str(workspace))
        ):
            try:
                from app.remote import Remote

                remote = Remote()
                try:
                    remote.command(f"rm -rf {shlex.quote(str(workspace))}", timeout=30, attempts=1)
                    result["remote"] = True
                finally:
                    remote.close()
            except Exception:
                pass
        return result

    @router.delete("/api/admin/jobs/{job_id}", dependencies=[Depends(require_admin)])
    def delete_job(job_id: str):
        row = store.get(job_id)
        if row is None:
            raise HTTPException(404, "Job not found")
        if row.get("status") == "running":
            raise HTTPException(409, "任务正在进行中，暂时不能删除。")
        rows = [row]
        # A rigged model is derived from its source job; remove it too.
        with store.connect() as conn:
            children = conn.execute(
                "SELECT * FROM jobs WHERE request_key=?", (f"rig-v1:{job_id}",)
            ).fetchall()
        rows.extend(r for r in children if r.get("id") != job_id)
        for item in rows:
            store.delete_job_row(item["id"])
        files = []
        for item in rows:
            if item.get("status") not in ("queued", "running"):
                files.append({"id": item["id"], **_purge_files(item)})
        return {"ok": True, "deleted": [item["id"] for item in rows], "files": files}

    # ------------------------------------------------------------------ #
    # public: quality tier labels/hints for the generation page
    # ------------------------------------------------------------------ #

    @router.get("/api/quality")
    def public_quality():
        tiers = site_config.get_quality(store)
        return {
            "tiers": {
                name: {"label": data["label"], "hint": data["hint"], "note": data["note"]}
                for name, data in tiers.items()
            }
        }

    return router
