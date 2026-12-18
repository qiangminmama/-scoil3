"""Prepaid build credits and payment providers.

Two real providers share one order/ledger model:

* ``alipay`` – official Alipay Open Platform (precreate QR or page redirect).
* ``stripe`` – hosted Stripe Checkout plus signed webhook.

There is no simulated/cash-free channel: an unconfigured deployment reports
``unconfigured`` and refuses to create orders instead of granting credits.

One credit is one complete scene build: multi-view generation *or* photo
reconstruction. Reconstructing an already-charged view batch is free, and a
failed generation is refunded, so users are never charged for nothing.
"""

from __future__ import annotations

import hashlib
import hmac
import json
import os
import time
import uuid
from dataclasses import asdict, dataclass
from decimal import Decimal, InvalidOperation
from typing import Any
from urllib.parse import urlencode

import httpx


class BillingError(Exception):
    status = 400
    code = "billing_error"

    def __init__(self, message: str, *, balance: int | None = None):
        super().__init__(message)
        self.balance = balance


class InsufficientCredits(BillingError):
    status = 402
    code = "insufficient_credits"


class PaymentNotConfigured(BillingError):
    status = 503
    code = "payment_not_configured"


class PaymentProviderError(BillingError):
    status = 502
    code = "payment_provider_error"


@dataclass(frozen=True)
class Plan:
    id: str
    name: str
    credits: int
    amount_cents: int
    note: str
    highlight: bool = False

    def public(self) -> dict[str, Any]:
        return {
            **asdict(self),
            "price": f"{self.amount_cents / 100:.2f}",
            "unit": round(self.amount_cents / self.credits / 100, 2),
        }


PLANS: tuple[Plan, ...] = (
    Plan("starter", "体验包", 3, 290, "先做 3 个场景，验证效果", False),
    Plan("standard", "标准包", 12, 990, "最常买的一档，约 ¥0.82 / 次", True),
    Plan("studio", "工作室包", 40, 2990, "批量交付，单价最低", False),
)
def plans(store=None) -> tuple[Plan, ...]:
    """Current plan list: admin-edited settings when a store is given."""
    if store is not None:
        try:
            from app import site_config

            items = site_config.get_plans(store)
            return tuple(
                Plan(
                    item["id"], item["name"], int(item["credits"]),
                    int(item["amount_cents"]), item.get("note", ""),
                    bool(item.get("highlight")),
                )
                for item in items
            )
        except Exception:
            pass
    return PLANS


PLAN_BY_ID = {plan.id: plan for plan in PLANS}


def _env(name: str, default: str = "") -> str:
    return (os.environ.get(name) or default).strip()


def currency() -> str:
    return _env("SF_CURRENCY", "CNY").upper()


def require_email_verify() -> bool:
    """Gate generation on a verified email, but only when mail can be sent."""
    if _env("SF_REQUIRE_EMAIL_VERIFY", "1").lower() not in {"1", "true", "yes", "on"}:
        return False
    try:
        from app import mailer

        return mailer.configured()
    except Exception:
        return False


def enforced() -> bool:
    return _env("SF_BILLING_ENFORCE", "1").lower() in {"1", "true", "yes", "on"}


def trial_credits(store=None) -> int:
    if store is not None:
        try:
            from app import site_config

            override = site_config.trial_credits_override(store)
            if override is not None:
                return override
        except Exception:
            pass
    try:
        return max(0, int(_env("SF_TRIAL_CREDITS", "1")))
    except ValueError:
        return 1


def public_base_url() -> str:
    return _env("SF_PUBLIC_BASE_URL", "http://127.0.0.1:8012").rstrip("/")


def alipay_configured() -> bool:
    try:
        from app import alipay_client

        return alipay_client.configured()
    except Exception:
        return False


def stripe_configured() -> bool:
    return bool(_env("STRIPE_SECRET_KEY"))


def provider_name() -> str:
    raw = _env("SF_PAYMENT_PROVIDER", "auto").lower()
    if raw in {"alipay", "stripe"}:
        return raw
    if alipay_configured():
        return "alipay"
    if stripe_configured():
        return "stripe"
    # Never fabricate a settlement channel: without credentials the only
    # honest answer is that payments are not configured yet.
    return "unconfigured"


def build_ref(client_id: str, kind: str, digest: str) -> str:
    """One charge per client and input: retries and quality changes reuse it."""
    return f"job:{client_id}:{kind}:{digest}"


def plan_catalog(store=None) -> list[dict[str, Any]]:
    return [plan.public() for plan in plans(store)]


def public_order(order: dict[str, Any] | None) -> dict[str, Any] | None:
    if order is None:
        return None
    return {
        "id": order["id"],
        "plan": order["plan"],
        "credits": order["credits"],
        "amount_cents": order["amount_cents"],
        "currency": order["currency"],
        "provider": order["provider"],
        "status": order["status"],
        "pay_url": order.get("pay_url"),
        "qr_code": order.get("qr_code"),
        "created": order["created"],
        "expires_at": order["expires_at"],
        "paid_at": order.get("paid_at"),
    }


# --------------------------------------------------------------------------- #
# credits
# --------------------------------------------------------------------------- #


class Billing:
    """Credit operations shared by the API and the payment callbacks."""

    def __init__(self, store):
        self.store = store

    def ensure_trial(self, client_id: str) -> None:
        amount = trial_credits(self.store)
        if not enforced() or amount <= 0:
            return
        # Trial is per account. Anonymous browser ids are never granted credits,
        # so clearing localStorage cannot farm free generations.
        if not client_id.startswith("user:"):
            return
        self.store.grant_credits(client_id, amount, "trial", "welcome")

    def snapshot(self, client_id: str) -> dict[str, Any]:
        self.ensure_trial(client_id)
        self.expire_stale()
        return {
            "client_id": client_id,
            "credits": self.store.balance(client_id),
            "enforce": enforced(),
            "provider": provider_name(),
            "currency": currency(),
            "trial_credits": trial_credits(self.store),
            "plans": plan_catalog(self.store),
            "ledger": self.store.ledger(client_id, 20),
            "orders": [public_order(o) for o in self.store.list_orders(client_id, 20)],
        }

    def require(self, client_id: str, credits: int = 1) -> None:
        """Cheap pre-check; the authoritative check happens inside ``charge``."""
        if not enforced():
            return
        self.ensure_trial(client_id)
        balance = self.store.balance(client_id)
        if balance < credits:
            raise InsufficientCredits(
                f"建场额度不足：需要 {credits} 次，当前剩余 {balance} 次。请先购买额度。",
                balance=balance,
            )

    def reserve(self, client_id: str, ref: str, *, credits: int = 1,
                reason: str = "build") -> str:
        """Charge ``ref`` once. Returns charged/already/disabled."""
        if not enforced():
            return "disabled"
        self.ensure_trial(client_id)
        result = self.store.charge(client_id, credits, reason, ref)
        if result == "insufficient":
            raise InsufficientCredits(
                f"建场额度不足：需要 {credits} 次，当前剩余 {self.store.balance(client_id)} 次。请先购买额度。",
                balance=self.store.balance(client_id),
            )
        return result

    def release(self, ref: str) -> None:
        if enforced():
            self.store.release_charge(ref)

    def expire_stale(self) -> None:
        for order in self.store.list_pending_orders():
            if order["expires_at"] < time.time():
                self.store.set_order_status(order["id"], "expired")


# --------------------------------------------------------------------------- #
# ordering
# --------------------------------------------------------------------------- #


def create_order(store, client_id: str, plan_id: str) -> dict[str, Any]:
    plan = next((p for p in plans(store) if p.id == plan_id), None)
    if plan is None:
        raise BillingError("未知的额度套餐。")
    provider = provider_name()
    if provider == "unconfigured":
        raise PaymentNotConfigured(
            "支付通道尚未开通：请先配置支付宝应用（SF_ALIPAY_APP_ID / 应用私钥 / 支付宝公钥）或 Stripe。"
        )
    if provider == "alipay" and not alipay_configured():
        raise PaymentNotConfigured(
            "支付宝未配置：需要 SF_ALIPAY_APP_ID、SF_ALIPAY_APP_PRIVATE_KEY、SF_ALIPAY_PUBLIC_KEY。"
        )
    if provider == "stripe" and not stripe_configured():
        raise PaymentNotConfigured("Stripe 未配置：需要 STRIPE_SECRET_KEY。")

    order_id = uuid.uuid4().hex
    store.create_order(
        order_id=order_id,
        client_id=client_id,
        plan=plan.id,
        credits=plan.credits,
        amount_cents=plan.amount_cents,
        currency=currency(),
        provider=provider,
        expires_at=time.time() + 30 * 60,
    )
    try:
        if provider == "alipay":
            _start_alipay(store, order_id, plan)
        elif provider == "stripe":
            _start_stripe(store, order_id, plan)
    except BillingError:
        store.set_order_status(order_id, "failed")
        raise
    except (httpx.HTTPError, OSError, ValueError, KeyError, TypeError) as exc:
        store.set_order_status(order_id, "failed")
        raise PaymentProviderError(f"创建支付单失败：{type(exc).__name__}") from None
    return store.get_order(order_id)


def _subject(plan: Plan) -> str:
    return f"Scoil3 建场额度 · {plan.name}（{plan.credits} 次）"


# ---- Alipay ---------------------------------------------------------------- #


def _key_body(value: str) -> str:
    """Raw base64 body of a PEM key, from inline PEM, a file path, or bare base64.

    The Alipay SDK adds the PEM markers itself, so the wrapped body is the only
    shape it accepts; passing markers through would break the signature.
    """
    candidate = (value or "").strip()
    if not candidate:
        return ""
    if "-----BEGIN" in candidate:
        body = candidate
    elif os.path.isfile(candidate):
        with open(candidate, encoding="utf-8") as handle:
            body = handle.read()
    else:
        return "".join(candidate.split())
    kept = [line for line in body.splitlines() if "-----" not in line]
    return "".join("".join(kept).split())


def _signable(params: dict[str, str]) -> str:
    return "&".join(
        f"{key}={params[key]}"
        for key in sorted(params)
        if key not in {"sign", "sign_type"} and params[key] not in (None, "")
    )


def alipay_sign(params: dict[str, str], private_key: str | None = None) -> str:
    """RSA2 signature, produced by the official SDK (PKCS#1 key for Python)."""
    from alipay.aop.api.util.SignatureUtils import sign_with_rsa2

    body = _key_body(private_key or _env("SF_ALIPAY_APP_PRIVATE_KEY"))
    if not body:
        raise PaymentProviderError("支付宝应用私钥未配置。")
    return sign_with_rsa2(body, _signable(params), "utf-8")


def alipay_verify(params: dict[str, str], public_key: str | None = None) -> bool:
    """Verify an async notification signature with the official SDK."""
    signature = params.get("sign", "")
    if not signature:
        return False
    body = _key_body(public_key or _env("SF_ALIPAY_PUBLIC_KEY"))
    if not body:
        return False
    try:
        from alipay.aop.api.util.SignatureUtils import verify_with_rsa

        # verify_with_rsa forwards the message straight to rsa.verify, which
        # wants bytes (sign_with_rsa2 encodes on its own side).
        return bool(verify_with_rsa(body, _signable(params).encode("utf-8"), signature))
    except Exception:  # bad base64, wrong key, unsupported algorithm
        return False


def _alipay_params(method: str) -> dict[str, str]:
    return {
        "app_id": _env("SF_ALIPAY_APP_ID"),
        "method": method,
        "format": "JSON",
        "charset": "utf-8",
        "sign_type": "RSA2",
        "timestamp": time.strftime("%Y-%m-%d %H:%M:%S"),
        "version": "1.0",
        "notify_url": f"{public_base_url()}/api/payments/alipay/notify",
    }


def _start_alipay(store, order_id: str, plan: Plan) -> None:
    method = _env("SF_ALIPAY_METHOD", "page").lower()
    biz = {
        "out_trade_no": order_id,
        "total_amount": f"{plan.amount_cents / 100:.2f}",
        "subject": _subject(plan),
    }
    gateway = _env("SF_ALIPAY_GATEWAY", "https://openapi.alipay.com/gateway.do")

    if method != "precreate":
        # AI 网页应用收款 uses alipay.trade.page.pay only. The form is rendered
        # on demand by /api/orders/{id}/pay so the URL never carries a stale form.
        store.update_order_payment(
            order_id, pay_url=f"{public_base_url()}/api/orders/{order_id}/pay"
        )
        return

    params = _alipay_params("alipay.trade.precreate")
    params["biz_content"] = json.dumps(biz, ensure_ascii=False)
    params["sign"] = alipay_sign(params)
    with httpx.Client(timeout=httpx.Timeout(20, connect=8)) as client:
        response = client.post(gateway, data=params)
        response.raise_for_status()
        payload = response.json()
    body = payload.get("alipay_trade_precreate_response") or {}
    if body.get("code") != "10000" or not body.get("qr_code"):
        detail = body.get("sub_msg") or body.get("msg") or "未知错误"
        raise PaymentProviderError(f"支付宝下单失败：{detail}")
    store.update_order_payment(order_id, qr_code=body["qr_code"])


def alipay_app_id() -> str:
    try:
        from app import alipay_client

        return alipay_client.credentials()["app_id"]
    except Exception:
        return _env("SF_ALIPAY_APP_ID")


def alipay_public_key() -> str:
    try:
        from app import alipay_client

        return alipay_client.credentials()["alipay_public_key"]
    except Exception:
        return _env("SF_ALIPAY_PUBLIC_KEY")


def alipay_notify(billing: Billing, form: dict[str, str]) -> tuple[bool, str]:
    """Verify and settle one async notification. Returns (ack, reply text)."""
    if not alipay_verify(form, alipay_public_key()):
        return False, "failure"
    if form.get("app_id") != alipay_app_id():
        return False, "failure"
    order = billing.store.get_order(form.get("out_trade_no", ""))
    if order is None:
        return False, "failure"
    if order["provider"] != "alipay":
        return False, "failure"
    status = form.get("trade_status", "")
    if status not in {"TRADE_SUCCESS", "TRADE_FINISHED"}:
        return True, "success"
    # Refund, close and settlement notices can carry a TRADE_* status too. They
    # acknowledge the same trade but are not a payment and must never grant
    # credits, so they are acknowledged and dropped.
    if any(form.get(key) for key in ("out_biz_no", "gmt_refund", "refund_fee")):
        return True, "success"
    try:
        paid_cents = int((Decimal(form.get("total_amount", "0")) * 100).quantize(Decimal("1")))
    except (InvalidOperation, ValueError):
        return False, "failure"
    if paid_cents != int(order["amount_cents"]):
        return False, "failure"
    if form.get("seller_id") and _env("SF_ALIPAY_SELLER_ID"):
        if form["seller_id"] != _env("SF_ALIPAY_SELLER_ID"):
            return False, "failure"
    billing.store.mark_order_paid(order["id"], form.get("trade_no"))
    return True, "success"


# ---- Stripe ---------------------------------------------------------------- #


def _start_stripe(store, order_id: str, plan: Plan) -> None:
    base = public_base_url()
    data = {
        "mode": "payment",
        "success_url": f"{base}/pricing?order={order_id}&paid=1",
        "cancel_url": f"{base}/pricing?order={order_id}&canceled=1",
        "client_reference_id": order_id,
        "metadata[order_id]": order_id,
        "line_items[0][quantity]": "1",
        "line_items[0][price_data][currency]": currency().lower(),
        "line_items[0][price_data][unit_amount]": str(plan.amount_cents),
        "line_items[0][price_data][product_data][name]": _subject(plan),
    }
    with httpx.Client(timeout=httpx.Timeout(20, connect=8)) as client:
        response = client.post(
            "https://api.stripe.com/v1/checkout/sessions",
            data=data,
            auth=(_env("STRIPE_SECRET_KEY"), ""),
        )
        response.raise_for_status()
        session = response.json()
    if not session.get("url"):
        raise PaymentProviderError("Stripe 未返回支付链接。")
    store.update_order_payment(
        order_id, pay_url=session["url"], provider_order_id=session.get("id")
    )


def stripe_verify(payload: bytes, signature_header: str, secret: str,
                  tolerance: int = 300) -> bool:
    parts: dict[str, list[str]] = {}
    for chunk in signature_header.split(","):
        if "=" not in chunk:
            continue
        key, value = chunk.split("=", 1)
        parts.setdefault(key.strip(), []).append(value.strip())
    try:
        timestamp = int(parts["t"][0])
    except (KeyError, ValueError):
        return False
    if tolerance and abs(time.time() - timestamp) > tolerance:
        return False
    expected = hmac.new(
        secret.encode("utf-8"), f"{timestamp}.".encode("utf-8") + payload,
        hashlib.sha256,
    ).hexdigest()
    return any(hmac.compare_digest(expected, candidate) for candidate in parts.get("v1", []))


def stripe_webhook(billing: Billing, payload: bytes, signature_header: str) -> tuple[bool, str]:
    secret = _env("STRIPE_WEBHOOK_SECRET")
    if not secret:
        return False, "webhook secret missing"
    if not stripe_verify(payload, signature_header, secret):
        return False, "invalid signature"
    try:
        event = json.loads(payload.decode("utf-8"))
    except (ValueError, UnicodeDecodeError):
        return False, "invalid payload"
    kind = event.get("type")
    obj = (event.get("data") or {}).get("object") or {}
    order_id = (obj.get("metadata") or {}).get("order_id") or obj.get("client_reference_id")
    if not order_id:
        return True, "ignored"
    order = billing.store.get_order(order_id)
    if order is None or order["provider"] != "stripe":
        return False, "unknown order"
    if kind == "checkout.session.expired":
        billing.store.set_order_status(order_id, "expired")
        return True, "ok"
    if kind not in {"checkout.session.completed", "checkout.session.async_payment_succeeded"}:
        return True, "ignored"
    if obj.get("payment_status") != "paid":
        return True, "ignored"
    if obj.get("amount_total") is not None and int(obj["amount_total"]) != int(order["amount_cents"]):
        return False, "amount mismatch"
    billing.store.mark_order_paid(order_id, obj.get("id"))
    return True, "ok"


# --------------------------------------------------------------------------- #
# web-pay runtime operations (alipay.trade.page.pay family)
# --------------------------------------------------------------------------- #


def _amount_yuan(cents: int) -> str:
    return f"{int(cents) / 100:.2f}"


def alipay_page_form(order: dict[str, Any], store=None) -> str:
    """Auto-submitting page form for alipay.trade.page.pay."""
    from app import alipay_client

    plan = next((p for p in plans(store) if p.id == order["plan"]), None)
    subject = _subject(plan) if plan else f"Scoil3 建场额度（{order['plan']}）"
    return alipay_client.page_pay_form(
        out_trade_no=order["id"],
        total_amount=_amount_yuan(order["amount_cents"]),
        subject=subject,
        notify_url=f"{public_base_url()}/api/payments/alipay/notify",
        return_url=f"{public_base_url()}/pay/return?order={order['id']}",
    )


def alipay_query(store, order: dict[str, Any]) -> dict[str, Any]:
    """Query the trade and settle the order when Alipay reports success."""
    from app import alipay_client

    result = alipay_client.trade_query(order["id"])
    status = str(result.get("trade_status", ""))
    if (
        result.get("code") == "10000"
        and status in {"TRADE_SUCCESS", "TRADE_FINISHED"}
        and str(result.get("out_trade_no") or order["id"]) == order["id"]
        and _amount_matches(result.get("total_amount"), order["amount_cents"])
    ):
        store.mark_order_paid(order["id"], result.get("trade_no"))
    return result


def _amount_matches(value: Any, cents: int) -> bool:
    if value in (None, ""):
        return True  # some responses omit it; the trade no/status still gate
    try:
        return int((Decimal(str(value)) * 100).quantize(Decimal("1"))) == int(cents)
    except (InvalidOperation, ValueError):
        return False


def alipay_refund(order: dict[str, Any], reason: str = "用户申请退款") -> dict[str, Any]:
    from app import alipay_client

    return alipay_client.trade_refund(
        order["id"],
        _amount_yuan(order["amount_cents"]),
        reason,
        out_request_no=refund_request_no(order),
    )


def refund_request_no(order: dict[str, Any]) -> str:
    """Stable per refund attempt: a retry reuses it, a new amount gets a new one."""
    return f"refund-{order['id']}-{int(order['amount_cents'])}"


def alipay_refund_query(order: dict[str, Any]) -> dict[str, Any]:
    from app import alipay_client

    return alipay_client.refund_query(
        order["id"], out_request_no=refund_request_no(order)
    )


def alipay_close(order: dict[str, Any]) -> dict[str, Any]:
    from app import alipay_client

    return alipay_client.trade_close(order["id"])
