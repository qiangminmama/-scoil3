"""HTTP surface for prepaid build credits and payment callbacks.

Paths and response shapes match ``frontend/src/api.ts`` and ``docs/payments.md``.
Settlement logic lives in ``app/payments.py``; this module only parses requests.
"""

from __future__ import annotations

import json
import os
import re
import time

from fastapi import APIRouter, Header, HTTPException, Request, Response
from fastapi.responses import HTMLResponse, JSONResponse, PlainTextResponse, RedirectResponse
from pydantic import BaseModel, Field

from app import auth, mailer, payments
from app.store import Store

_CLIENT_RE = re.compile(r"[A-Za-z0-9-]{8,64}")


class OrderIn(BaseModel):
    plan: str = Field(min_length=1, max_length=40)


class RegisterIn(BaseModel):
    email: str = Field(min_length=3, max_length=254)
    password: str = Field(min_length=8, max_length=256)
    name: str | None = Field(default=None, max_length=80)


class LoginIn(BaseModel):
    email: str = Field(min_length=3, max_length=254)
    password: str = Field(min_length=1, max_length=256)


class EmailIn(BaseModel):
    email: str = Field(min_length=3, max_length=254)


class TokenIn(BaseModel):
    token: str = Field(min_length=10, max_length=200)


class ResetIn(BaseModel):
    token: str = Field(min_length=10, max_length=200)
    password: str = Field(min_length=8, max_length=256)


def _set_session(response: Response, token: str) -> None:
    secure = os.environ.get("SF_PUBLIC_BASE_URL", "").startswith("https://")
    response.set_cookie(
        auth.SESSION_COOKIE, token, max_age=auth.SESSION_TTL, httponly=True,
        samesite="lax", secure=secure, path="/",
    )


def build_billing_router(store: Store) -> APIRouter:
    billing = payments.Billing(store)
    router = APIRouter()

    def client_of(header: str | None, request: Request | None = None) -> str:
        """Credit identity: a signed-in user's account, else the anonymous browser id."""
        if request is not None:
            user = auth.user_from_token(store, request.cookies.get(auth.SESSION_COOKIE))
            if user is not None:
                return f"user:{user['id']}"
        value = (header or "").strip()
        if not _CLIENT_RE.fullmatch(value):
            raise HTTPException(400, "缺少有效的 X-SF-Client 标识。")
        return value

    @router.get("/api/auth/me")
    def auth_me(request: Request):
        user = auth.user_from_token(store, request.cookies.get(auth.SESSION_COOKIE))
        return {
            "user": auth.public_user(user, store) if user else None,
            "github": auth.github_configured(),
            "emailConfigured": mailer.configured(),
            "requireEmailVerify": payments.require_email_verify(),
        }

    def _send_verification(user: dict) -> bool:
        email = (user.get("email") or "").strip()
        if not email or user.get("email_verified") or not mailer.configured():
            return False
        if time.time() - store.email_token_age(user["id"], "verify") < 60:
            return True
        token = auth.issue_email_token(store, user["id"], "verify", auth.VERIFY_TTL)
        link = auth.verification_link(token)
        text = chr(10).join([
            "你好，",
            "",
            "欢迎使用 Scoil3 三维工坊。请在 24 小时内打开下面的链接验证邮箱：",
            "",
            link,
            "",
            "验证后即可使用额度生成 3D 模型。如果不是你本人操作，请忽略这封邮件。",
        ])
        try:
            mailer.send(email, "验证你的 Scoil3 邮箱", text)
        except mailer.MailError:
            return False
        return True

    def _merge_anonymous(header: str | None, user: dict) -> int:
        """Fold credits bought while signed out into the account."""
        value = (header or "").strip()
        if not value or not _CLIENT_RE.fullmatch(value):
            return 0
        return store.merge_client(value, f"user:{user['id']}")

    @router.post("/api/auth/register", status_code=201)
    def register(body: RegisterIn, response: Response,
                 x_sf_client: str | None = Header(default=None, alias="X-SF-Client")):
        user = auth.register_email(store, body.email, body.password, body.name)
        _set_session(response, auth.issue_session(store, user["id"]))
        _merge_anonymous(x_sf_client, user)
        sent = _send_verification(store.get_user(user["id"]))
        return {"user": auth.public_user(store.get_user(user["id"]), store),
                "verificationSent": sent}

    @router.post("/api/auth/login")
    def login(body: LoginIn, response: Response,
              x_sf_client: str | None = Header(default=None, alias="X-SF-Client")):
        user = auth.login_email(store, body.email, body.password)
        _set_session(response, auth.issue_session(store, user["id"]))
        _merge_anonymous(x_sf_client, user)
        return {"user": auth.public_user(store.get_user(user["id"]), store)}

    @router.post("/api/auth/logout")
    def logout(request: Request, response: Response):
        auth.end_session(store, request.cookies.get(auth.SESSION_COOKIE))
        response.delete_cookie(auth.SESSION_COOKIE, path="/")
        return {"ok": True}

    @router.post("/api/auth/verify-request")
    def verify_request(body: EmailIn):
        try:
            email = auth.normalize_email(body.email)
        except auth.AuthError:
            return {"ok": True, "emailConfigured": mailer.configured()}
        user = store.get_user_by_email(email)
        if user is not None and not user.get("email_verified"):
            _send_verification(user)
        # Always the same answer: this endpoint must not reveal accounts.
        return {"ok": True, "emailConfigured": mailer.configured()}

    @router.get("/api/auth/verify")
    def verify_page(token: str = ""):
        # Mail scanners (Gmail, QQ) prefetch links; a GET must never consume the
        # token. Forward to the confirmation page where the user clicks.
        return RedirectResponse(f"{auth.public_base()}/verify?token={token}", status_code=302)

    @router.post("/api/auth/verify")
    def verify_confirm(body: TokenIn, response: Response):
        user_id = store.consume_email_token(auth._token_hash(body.token), "verify")
        if not user_id:
            raise HTTPException(400, "验证链接已失效，请回到网站重新发送验证邮件。")
        store.set_email_verified(user_id)
        _set_session(response, auth.issue_session(store, user_id))
        user = store.get_user(user_id)
        return {"ok": True, "user": auth.public_user(user, store) if user else None}

    @router.post("/api/auth/password/forgot")
    def forgot_password(body: EmailIn):
        try:
            email = auth.normalize_email(body.email)
        except auth.AuthError:
            return {"ok": True, "emailConfigured": mailer.configured()}
        user = store.get_user_by_email(email)
        if (user is not None and user.get("password_hash")
                and time.time() - store.email_token_age(user["id"], "reset") >= 60):
            token = auth.issue_email_token(store, user["id"], "reset", auth.RESET_TTL)
            link = auth.reset_link(token)
            text = chr(10).join([
                "你好，",
                "",
                "我们收到了重置 Scoil3 密码的请求。请在 1 小时内打开下面的链接设置新密码：",
                "",
                link,
                "",
                "如果不是你本人操作，请忽略这封邮件，你的密码不会被修改。",
            ])
            link_html = f'<p><a href="{link}">设置新密码</a></p>'
            try:
                mailer.send(email, "重置你的 Scoil3 密码", text, link_html)
            except mailer.MailError:
                pass
        return {"ok": True, "emailConfigured": mailer.configured()}

    @router.post("/api/auth/password/reset")
    def reset_password(body: ResetIn):
        user_id = store.consume_email_token(auth._token_hash(body.token), "reset")
        if not user_id:
            raise HTTPException(400, "重置链接已失效，请重新申请。")
        store.update_password(user_id, auth.hash_password(body.password))
        # Old sessions must not survive a password change.
        store.delete_sessions_for_user(user_id)
        return {"ok": True}

    @router.get("/api/auth/github/login")
    def github_login():
        return RedirectResponse(auth.github_authorize_url(store), status_code=302)

    @router.get("/api/auth/github/callback")
    def github_callback(code: str = "", state: str = "", error: str = "",
                        x_sf_client: str | None = Header(default=None, alias="X-SF-Client")):
        if error:
            return RedirectResponse("/pricing?auth=denied", status_code=302)
        try:
            user = auth.github_sign_in(store, code, state)
        except auth.AuthError:
            return RedirectResponse("/pricing?auth=failed", status_code=302)
        response = RedirectResponse("/pricing?auth=ok", status_code=302)
        _set_session(response, auth.issue_session(store, user["id"]))
        _merge_anonymous(x_sf_client, user)
        return response

    @router.get("/api/billing/plans")
    def plans():
        provider = payments.provider_name()
        return {
            "enforce": payments.enforced(),
            "provider": provider,
            "currency": payments.currency(),
            "trialCredits": payments.trial_credits(store),
            "plans": payments.plan_catalog(store),
            "configured": {
                "alipay": payments.alipay_configured(),
                "stripe": payments.stripe_configured(),
            },
        }

    @router.get("/api/billing/me")
    def me(request: Request, x_sf_client: str | None = Header(default=None, alias="X-SF-Client")):
        return billing.snapshot(client_of(x_sf_client, request))

    @router.post("/api/orders", status_code=201)
    def create(body: OrderIn, request: Request,
               x_sf_client: str | None = Header(default=None, alias="X-SF-Client")):
        client_id = client_of(x_sf_client, request)
        billing.expire_stale()
        return payments.public_order(payments.create_order(store, client_id, body.plan))

    @router.get("/api/orders/{order_id}")
    def read_order(order_id: str, request: Request,
                   x_sf_client: str | None = Header(default=None, alias="X-SF-Client")):
        client_id = client_of(x_sf_client, request)
        order = store.get_order(order_id)
        if order is None or order["client_id"] != client_id:
            raise HTTPException(404, "订单不存在。")
        billing.expire_stale()
        return payments.public_order(store.get_order(order_id))

    @router.post("/api/orders/{order_id}/cancel")
    def cancel_order(order_id: str, request: Request,
                     x_sf_client: str | None = Header(default=None, alias="X-SF-Client")):
        client_id = client_of(x_sf_client, request)
        order = store.get_order(order_id)
        if order is None or order["client_id"] != client_id:
            raise HTTPException(404, "订单不存在。")
        if order["status"] != "pending":
            raise HTTPException(409, "只有待支付的订单可以取消。")
        store.set_order_status(order_id, "canceled")
        return payments.public_order(store.get_order(order_id))

    def alipay_form_for(order_id: str) -> str:
        order = store.get_order(order_id)
        if order is None:
            raise HTTPException(404, "订单不存在。")
        if order["provider"] != "alipay":
            raise HTTPException(400, "该订单不是支付宝订单。")
        billing.expire_stale()
        order = store.get_order(order_id)
        if order["status"] != "pending":
            raise HTTPException(409, "订单已不是待支付状态。")
        try:
            return payments.alipay_page_form(order, store)
        except Exception as exc:
            raise HTTPException(502, f"生成支付表单失败：{type(exc).__name__}") from None

    @router.get("/api/orders/{order_id}/status")
    def order_status(order_id: str):
        # Read-only status for the post-payment return page. The order id is an
        # unguessable uuid and this exposes no client identity; settlement still
        # happens through the signed async notification or the owner's query.
        order = store.get_order(order_id)
        if order is None:
            raise HTTPException(404, "订单不存在。")
        return {
            "id": order["id"],
            "status": order["status"],
            "plan": order["plan"],
            "credits": order["credits"],
            "amount_cents": order["amount_cents"],
            "currency": order["currency"],
        }

    @router.get("/api/orders/{order_id}/pay", response_class=HTMLResponse)
    def pay_page(order_id: str):
        # Opened as a top-level browser navigation, so no X-SF-Client header is
        # available; the order id is an unguessable uuid and the form only lets
        # the visitor pay for it. All read/modify endpoints keep the owner check.
        return HTMLResponse(alipay_form_for(order_id))

    @router.post("/api/orders/{order_id}/pay-form")
    def pay_form(order_id: str, request: Request,
                 x_sf_client: str | None = Header(default=None, alias="X-SF-Client")):
        """Same form for in-page rendering: alipay.trade.page.pay returns HTML,
        not a URL, so the browser must render and submit it itself."""
        client_id = client_of(x_sf_client, request)
        order = store.get_order(order_id)
        if order is None or order["client_id"] != client_id:
            raise HTTPException(404, "订单不存在。")
        return Response(alipay_form_for(order_id), media_type="text/html; charset=utf-8")

    @router.post("/api/orders/{order_id}/query")
    def query_order(order_id: str, request: Request,
                    x_sf_client: str | None = Header(default=None, alias="X-SF-Client")):
        client_id = client_of(x_sf_client, request)
        order = store.get_order(order_id)
        if order is None or order["client_id"] != client_id:
            raise HTTPException(404, "订单不存在。")
        trade: dict = {}
        if order["provider"] == "alipay":
            try:
                trade = payments.alipay_query(store, order)
            except Exception as exc:
                raise HTTPException(502, f"查询支付宝交易失败：{type(exc).__name__}") from None
        return {"order": payments.public_order(store.get_order(order_id)), "trade": trade}

    @router.post("/api/orders/{order_id}/close")
    def close_order(order_id: str, request: Request,
                    x_sf_client: str | None = Header(default=None, alias="X-SF-Client")):
        client_id = client_of(x_sf_client, request)
        order = store.get_order(order_id)
        if order is None or order["client_id"] != client_id:
            raise HTTPException(404, "订单不存在。")
        if order["status"] != "pending":
            raise HTTPException(409, "只有待支付的订单可以关闭。")
        trade: dict = {}
        if order["provider"] == "alipay":
            try:
                trade = payments.alipay_close(order)
            except Exception as exc:
                raise HTTPException(502, f"关闭支付宝交易失败：{type(exc).__name__}") from None
        store.set_order_status(order_id, "canceled")
        return {"order": payments.public_order(store.get_order(order_id)), "trade": trade}

    @router.post("/api/orders/{order_id}/refund")
    def refund_order(order_id: str, request: Request,
                     x_sf_client: str | None = Header(default=None, alias="X-SF-Client")):
        client_id = client_of(x_sf_client, request)
        order = store.get_order(order_id)
        if order is None or order["client_id"] != client_id:
            raise HTTPException(404, "订单不存在。")
        if order["status"] != "paid":
            raise HTTPException(409, "只有已支付的订单可以退款。")
        if order["provider"] != "alipay":
            raise HTTPException(400, "该订单不支持在线退款。")
        try:
            trade = payments.alipay_refund(order)
        except Exception as exc:
            raise HTTPException(502, f"支付宝退款失败：{type(exc).__name__}") from None
        if trade.get("code") != "10000":
            raise HTTPException(502, f"支付宝退款失败：{trade.get('sub_msg') or trade.get('msg') or '未知错误'}")
        return {"trade": trade, "order": payments.public_order(store.get_order(order_id))}

    @router.post("/api/payments/alipay/notify")
    async def alipay_notify(request: Request):
        form = {k: str(v) for k, v in (await request.form()).items()}
        ack, reply = payments.alipay_notify(billing, form)
        return PlainTextResponse(reply, status_code=200 if ack else 400)

    @router.post("/api/payments/stripe/webhook")
    async def stripe_webhook(request: Request):
        payload = await request.body()
        signature = request.headers.get("stripe-signature", "")
        ok, reply = payments.stripe_webhook(billing, payload, signature)
        return JSONResponse({"received": ok, "result": reply}, status_code=200 if ok else 400)

    return router


def billing_error_response(exc: payments.BillingError) -> JSONResponse:
    body = {"detail": str(exc), "code": exc.code}
    if exc.balance is not None:
        body["balance"] = exc.balance
    return JSONResponse(body, status_code=exc.status)


def auth_error_response(exc: auth.AuthError) -> JSONResponse:
    return JSONResponse({"detail": str(exc)}, status_code=exc.status)


def install_error_handlers(app) -> None:
    """Map domain errors to the JSON shape the frontend already reads (`detail`)."""
    app.add_exception_handler(payments.BillingError, lambda _r, exc: billing_error_response(exc))
    app.add_exception_handler(auth.AuthError, lambda _r, exc: auth_error_response(exc))
