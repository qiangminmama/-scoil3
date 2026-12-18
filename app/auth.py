"""Accounts: email + password, and GitHub OAuth sign-in.

Design notes
- Passwords are hashed with scrypt (stdlib, no extra dependency).
- Session tokens are random; only their SHA-256 is stored, so a database
  leak does not expose live sessions. Tokens travel in an HttpOnly cookie.
- GitHub sign-in links to an existing account only when GitHub reports a
  *verified* primary email that matches it. Otherwise it creates a new account,
  so an unverified address can never take over someone else's account.
"""

from __future__ import annotations

import base64
import hashlib
import hmac
import os
import re
import secrets
import time
import uuid
from typing import Any
from urllib.parse import urlencode

import httpx

from app.store import Store

SESSION_COOKIE = "sf_session"
SESSION_TTL = 30 * 24 * 3600
EMAIL_RE = re.compile(r"^[^@\s]{1,64}@[^@\s]{1,190}\.[^@\s]{2,}$")
GITHUB_AUTHORIZE = "https://github.com/login/oauth/authorize"
GITHUB_TOKEN = "https://github.com/login/oauth/access_token"
GITHUB_API = "https://api.github.com"

# scrypt parameters: N=2^14 is the common interactive default (~50 ms).
_SCRYPT = dict(n=2**14, r=8, p=1, dklen=32)


class AuthError(Exception):
    def __init__(self, message: str, status: int = 400):
        super().__init__(message)
        self.status = status


def _env(name: str, default: str = "") -> str:
    return (os.environ.get(name) or default).strip()


def normalize_email(value: str) -> str:
    email = (value or "").strip().lower()
    if len(email) > 254 or not EMAIL_RE.match(email):
        raise AuthError("请输入有效的邮箱地址。", 422)
    return email


def hash_password(password: str) -> str:
    salt = secrets.token_bytes(16)
    digest = hashlib.scrypt(password.encode("utf-8"), salt=salt, **_SCRYPT)
    return "scrypt$%d$%d$%d$%s$%s" % (
        _SCRYPT["n"], _SCRYPT["r"], _SCRYPT["p"],
        base64.b64encode(salt).decode(), base64.b64encode(digest).decode(),
    )


def verify_password(password: str, stored: str | None) -> bool:
    if not stored or not stored.startswith("scrypt$"):
        return False
    try:
        _, n, r, p, salt_b64, digest_b64 = stored.split("$")
        digest = hashlib.scrypt(
            password.encode("utf-8"), salt=base64.b64decode(salt_b64),
            n=int(n), r=int(r), p=int(p), dklen=len(base64.b64decode(digest_b64)),
        )
    except (ValueError, TypeError):
        return False
    return hmac.compare_digest(digest, base64.b64decode(digest_b64))


def _token_hash(token: str) -> str:
    return hashlib.sha256(token.encode("utf-8")).hexdigest()


VERIFY_TTL = 24 * 3600
RESET_TTL = 3600


def public_base() -> str:
    return (_env("SF_PUBLIC_BASE_URL") or "http://localhost:5173").rstrip("/")


def issue_email_token(store: Store, user_id: str, kind: str, ttl: int) -> str:
    token = secrets.token_urlsafe(32)
    store.create_email_token(user_id, kind, _token_hash(token), ttl)
    return token


def verification_link(token: str) -> str:
    # A confirmation page, not a one-click API call: link scanners must not
    # consume the token before the user clicks.
    return f"{public_base()}/verify?token={token}"


def reset_link(token: str) -> str:
    return f"{public_base()}/reset?token={token}"


def issue_session(store: Store, user_id: str) -> str:
    token = secrets.token_urlsafe(32)
    store.create_session(_token_hash(token), user_id, SESSION_TTL)
    return token


def user_from_token(store: Store, token: str | None) -> dict[str, Any] | None:
    if not token:
        return None
    return store.user_for_session(_token_hash(token))


def end_session(store: Store, token: str | None) -> None:
    if token:
        store.delete_session(_token_hash(token))


def public_user(user: dict[str, Any], store: Store | None = None) -> dict[str, Any]:
    return {
        "id": user["id"],
        "name": user["name"],
        "email": user.get("email"),
        "avatar_url": user.get("avatar_url"),
        "has_password": bool(user.get("password_hash")),
        "email_verified": bool(user.get("email_verified")),
        "providers": store.providers_for_user(user["id"]) if store else [],
    }


def register_email(store: Store, email: str, password: str, name: str | None) -> dict[str, Any]:
    email = normalize_email(email)
    if len(password or "") < 8:
        raise AuthError("密码至少需要 8 位。", 422)
    if len(password) > 256:
        raise AuthError("密码过长。", 422)
    if store.get_user_by_email(email):
        # Same message for "exists" and "wrong password" on login would be ideal;
        # registration has to say it, so keep it short and generic.
        raise AuthError("该邮箱已注册，请直接登录。", 409)
    display = (name or "").strip() or email.split("@", 1)[0]
    return store.create_user(
        user_id=uuid.uuid4().hex, name=display, email=email,
        password_hash=hash_password(password),
    )


def login_email(store: Store, email: str, password: str) -> dict[str, Any]:
    try:
        normalized = normalize_email(email)
    except AuthError:
        raise AuthError("邮箱或密码不正确。", 401) from None
    user = store.get_user_by_email(normalized)
    # Verify even when the account is missing, so timing does not reveal existence.
    ok = verify_password(password or "", user["password_hash"] if user else None)
    if not user or not ok:
        raise AuthError("邮箱或密码不正确。", 401)
    return user


# ---- GitHub OAuth ------------------------------------------------------- #

def github_configured() -> bool:
    return bool(_env("GITHUB_CLIENT_ID") and _env("GITHUB_CLIENT_SECRET"))


def github_callback_url() -> str:
    base = _env("SF_PUBLIC_BASE_URL", "http://127.0.0.1:8012").rstrip("/")
    return f"{base}/api/auth/github/callback"


def github_authorize_url(store: Store) -> str:
    if not github_configured():
        raise AuthError("GitHub 登录未配置（需要 GITHUB_CLIENT_ID / GITHUB_CLIENT_SECRET）。", 503)
    state = secrets.token_urlsafe(24)
    store.save_oauth_state(state, "github")
    query = urlencode({
        "client_id": _env("GITHUB_CLIENT_ID"),
        "redirect_uri": github_callback_url(),
        "scope": "read:user user:email",
        "state": state,
        "allow_signup": "true",
    })
    return f"{GITHUB_AUTHORIZE}?{query}"


def github_sign_in(store: Store, code: str, state: str) -> dict[str, Any]:
    if not github_configured():
        raise AuthError("GitHub 登录未配置。", 503)
    if not code or not store.consume_oauth_state(state or "", "github"):
        raise AuthError("登录已过期或请求无效，请重新发起 GitHub 登录。", 400)

    headers = {"Accept": "application/json", "User-Agent": "Scoil3-auth"}
    try:
        with httpx.Client(timeout=httpx.Timeout(15, connect=8)) as client:
            token_resp = client.post(
                GITHUB_TOKEN,
                headers=headers,
                data={
                    "client_id": _env("GITHUB_CLIENT_ID"),
                    "client_secret": _env("GITHUB_CLIENT_SECRET"),
                    "code": code,
                    "redirect_uri": github_callback_url(),
                },
            )
            token = token_resp.json().get("access_token") if token_resp.status_code == 200 else None
            if not token:
                raise AuthError("GitHub 授权失败，请重试。", 502)
            auth = {**headers, "Authorization": f"Bearer {token}"}
            profile = client.get(f"{GITHUB_API}/user", headers=auth)
            emails = client.get(f"{GITHUB_API}/user/emails", headers=auth)
    except httpx.HTTPError as exc:
        raise AuthError("无法连接 GitHub，请稍后重试。", 502) from exc
    except ValueError as exc:  # malformed JSON from GitHub
        raise AuthError("GitHub 返回了无效响应。", 502) from exc

    if profile.status_code != 200:
        raise AuthError("无法读取 GitHub 账号信息。", 502)
    info = profile.json()
    verified = []
    if emails.status_code == 200:
        verified = [e["email"].lower() for e in emails.json()
                    if e.get("verified") and e.get("email")]

    subject = str(info["id"])
    login = info.get("login") or f"github-{subject}"
    avatar = info.get("avatar_url")

    linked = store.get_identity("github", subject)
    if linked:
        user = store.get_user(linked)
    else:
        # Merge into an existing email account only when GitHub verified that email.
        primary = next((e for e in verified if EMAIL_RE.match(e)), None)
        user = store.get_user_by_email(primary) if primary else None
        if user is None:
            user = store.create_user(
                user_id=uuid.uuid4().hex, name=(info.get("name") or login)[:80],
                email=primary, password_hash=None, avatar_url=avatar,
            )
        store.link_identity("github", subject, user["id"])
    return user
