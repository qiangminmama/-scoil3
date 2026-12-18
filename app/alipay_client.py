"""Official Alipay SDK wrapper for the web-pay product (Vibe Pay).

Production credentials come from the environment; the anonymous sandbox
writes ``.alipay-sandbox.json`` at the project root and is preferred when it
exists (its Apple/PC secret is only valid against the sandbox gateway).

Methods used by the AI 网页应用收款 contract:
    alipay.trade.page.pay   -> page form (page_execute)
    alipay.trade.query
    alipay.trade.refund
    alipay.trade.fastpay.refund.query
    alipay.trade.close
"""

from __future__ import annotations

import json
import os
from pathlib import Path
from typing import Any

SANDBOX_GATEWAY = "https://openapi-sandbox.dl.alipaydev.com/gateway.do"
PRODUCTION_GATEWAY = "https://openapi.alipay.com/gateway.do"


class AlipayConfigError(RuntimeError):
    pass


def _strip_pem(value: str) -> str:
    body = "\n".join(
        line for line in value.strip().splitlines()
        if "-----BEGIN" not in line and "-----END" not in line
    )
    return "".join(body.split())


def _sandbox_file() -> Path | None:
    explicit = os.environ.get("SF_ALIPAY_SANDBOX_FILE", "").strip()
    if explicit:
        return Path(explicit)
    candidate = Path(__file__).resolve().parents[1] / ".alipay-sandbox.json"
    return candidate if candidate.is_file() else None


def credentials() -> dict[str, str]:
    """app_id, private key (PKCS#1), Alipay public key and gateway.

    Sandbox wins when its file exists; otherwise production env vars are used.
    """
    # Explicit environment credentials win; the sandbox file is a local
    # development default (or forced with SF_ALIPAY_MODE=sandbox).
    app_id_env = os.environ.get("SF_ALIPAY_APP_ID", "").strip()
    private_env = _read_key(os.environ.get("SF_ALIPAY_APP_PRIVATE_KEY", ""))
    public_env = _read_key(os.environ.get("SF_ALIPAY_PUBLIC_KEY", ""))
    mode = os.environ.get("SF_ALIPAY_MODE", "").strip().lower()
    if app_id_env and private_env and public_env and mode != "sandbox":
        gateway = os.environ.get("SF_ALIPAY_GATEWAY", "").strip() or PRODUCTION_GATEWAY
        return {
            "app_id": app_id_env,
            "private_key": private_env,
            "alipay_public_key": public_env,
            "gateway": gateway,
            "mode": "production",
        }

    sandbox = _sandbox_file()
    if sandbox is not None:
        data = json.loads(sandbox.read_text(encoding="utf-8"))
        apps = data.get("appIds") or []
        if not apps:
            raise AlipayConfigError("沙箱配置缺少 appIds")
        app = apps[0]
        key = app.get("appPrivatePkcsKey") or app.get("appPrivateKey") or ""
        public = app.get("alipayPublicKey") or ""
        if not app.get("appId") or not key or not public:
            raise AlipayConfigError("沙箱配置缺少 appId / 私钥 / 支付宝公钥")
        return {
            "app_id": str(app["appId"]),
            "private_key": key,
            "alipay_public_key": public,
            "gateway": SANDBOX_GATEWAY,
            "mode": "sandbox",
        }

    raise AlipayConfigError(
        "支付宝未配置：需要 SF_ALIPAY_APP_ID、SF_ALIPAY_APP_PRIVATE_KEY、SF_ALIPAY_PUBLIC_KEY，"
        "或本地项目的 .alipay-sandbox.json"
    )


def _read_key(value: str) -> str:
    value = (value or "").strip()
    if not value:
        return ""
    if value.startswith("-----BEGIN"):
        return _strip_pem(value)
    # Base64 key material itself contains '/', so only absolute/relative paths
    # and key-file suffixes count. A missing configured path must fail closed.
    looks_like_path = (
        value.startswith(("/", "~"))
        or "\\" in value
        or (len(value) > 1 and value[1] == ":" and value[2:3] in ("\\", "/"))
        or value.lower().endswith((".pem", ".key"))
    )
    if looks_like_path:
        path = Path(value)
        if not path.is_file():
            # A configured path that does not exist must fail closed: treating
            # the path string as key material would make the provider look
            # configured and only fail later during signing.
            raise AlipayConfigError(f"支付宝密钥文件不存在：{path}")
        return _strip_pem(path.read_text(encoding="utf-8"))
    return _strip_pem(value)


def configured() -> bool:
    try:
        credentials()
        return True
    except (AlipayConfigError, OSError, ValueError):
        return False


def client():
    from alipay.aop.api.AlipayClientConfig import AlipayClientConfig
    from alipay.aop.api.DefaultAlipayClient import DefaultAlipayClient

    creds = credentials()
    config = AlipayClientConfig()
    config.server_url = creds["gateway"]
    config.app_id = creds["app_id"]
    config.app_private_key = creds["private_key"]
    config.alipay_public_key = creds["alipay_public_key"]
    config.charset = "utf-8"
    config.sign_type = "RSA2"
    return DefaultAlipayClient(alipay_client_config=config)


def _normalize(raw: Any) -> dict[str, Any]:
    if isinstance(raw, str):
        try:
            data = json.loads(raw)
        except ValueError:
            return {"raw": raw}
        for value in data.values():
            if isinstance(value, dict) and "code" in value:
                return value
        return data
    result: dict[str, Any] = {}
    for attr in ("code", "msg", "sub_code", "sub_msg", "trade_status", "total_amount",
                 "out_trade_no", "trade_no", "refund_fee", "buyer_logon_id"):
        value = getattr(raw, attr, None)
        if value not in (None, ""):
            result[attr] = value
    return result or {"raw": str(raw)}


def page_pay_form(out_trade_no: str, total_amount: str, subject: str,
                  notify_url: str | None, return_url: str | None) -> str:
    from alipay.aop.api.domain.AlipayTradePagePayModel import AlipayTradePagePayModel
    from alipay.aop.api.request.AlipayTradePagePayRequest import AlipayTradePagePayRequest

    request = AlipayTradePagePayRequest()
    if notify_url:
        request.notify_url = notify_url
    if return_url:
        request.return_url = return_url
    model = AlipayTradePagePayModel()
    model.out_trade_no = out_trade_no
    model.total_amount = total_amount
    model.subject = subject
    model.product_code = "FAST_INSTANT_TRADE_PAY"
    # Without an explicit expiry some cashier sessions are created already
    # closed ("交易因超时已失败"); 30 minutes is the usual website window.
    model.timeout_express = "30m"
    request.biz_model = model
    return client().page_execute(request)


def trade_query(out_trade_no: str) -> dict[str, Any]:
    from alipay.aop.api.domain.AlipayTradeQueryModel import AlipayTradeQueryModel
    from alipay.aop.api.request.AlipayTradeQueryRequest import AlipayTradeQueryRequest

    request = AlipayTradeQueryRequest()
    model = AlipayTradeQueryModel()
    model.out_trade_no = out_trade_no
    request.biz_model = model
    return _normalize(client().execute(request))


def trade_refund(out_trade_no: str, total_amount: str, reason: str = "用户申请退款",
                 out_request_no: str | None = None) -> dict[str, Any]:
    from alipay.aop.api.domain.AlipayTradeRefundModel import AlipayTradeRefundModel
    from alipay.aop.api.request.AlipayTradeRefundRequest import AlipayTradeRefundRequest

    request = AlipayTradeRefundRequest()
    model = AlipayTradeRefundModel()
    model.out_trade_no = out_trade_no
    model.refund_amount = total_amount
    model.refund_reason = reason
    # One id per refund attempt: retrying the same refund must reuse it so
    # Alipay cannot refund twice, while a new amount starts a new attempt.
    model.out_request_no = out_request_no or f"refund-{out_trade_no}-{total_amount}"
    request.biz_model = model
    return _normalize(client().execute(request))


def refund_query(out_trade_no: str, out_request_no: str | None = None) -> dict[str, Any]:
    from alipay.aop.api.domain.AlipayTradeFastpayRefundQueryModel import AlipayTradeFastpayRefundQueryModel
    from alipay.aop.api.request.AlipayTradeFastpayRefundQueryRequest import AlipayTradeFastpayRefundQueryRequest

    request = AlipayTradeFastpayRefundQueryRequest()
    model = AlipayTradeFastpayRefundQueryModel()
    model.out_trade_no = out_trade_no
    model.out_request_no = out_request_no or f"refund-{out_trade_no}"
    request.biz_model = model
    return _normalize(client().execute(request))


def trade_close(out_trade_no: str) -> dict[str, Any]:
    from alipay.aop.api.domain.AlipayTradeCloseModel import AlipayTradeCloseModel
    from alipay.aop.api.request.AlipayTradeCloseRequest import AlipayTradeCloseRequest

    request = AlipayTradeCloseRequest()
    model = AlipayTradeCloseModel()
    model.out_trade_no = out_trade_no
    request.biz_model = model
    return _normalize(client().execute(request))
