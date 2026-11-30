import hashlib
import hmac
import time

import pytest
from cryptography.hazmat.primitives import serialization
from cryptography.hazmat.primitives.asymmetric import rsa

from app import payments
from app.store import Store


@pytest.fixture()
def store(tmp_path):
    return Store(tmp_path)


@pytest.fixture()
def keypair():
    key = rsa.generate_private_key(public_exponent=65537, key_size=2048)
    private = key.private_bytes(
        serialization.Encoding.PEM,
        serialization.PrivateFormat.PKCS8,
        serialization.NoEncryption(),
    ).decode()
    public = key.public_key().public_bytes(
        serialization.Encoding.PEM,
        serialization.PublicFormat.SubjectPublicKeyInfo,
    ).decode()
    return private, public


def test_trial_and_charge_are_idempotent(store, monkeypatch):
    monkeypatch.setenv("SF_BILLING_ENFORCE", "1")
    monkeypatch.setenv("SF_TRIAL_CREDITS", "1")
    billing = payments.Billing(store)

    billing.ensure_trial("client-abc")
    billing.ensure_trial("client-abc")
    assert store.balance("client-abc") == 1

    assert billing.reserve("client-abc", "views:abc") == "charged"
    assert store.balance("client-abc") == 0
    assert billing.reserve("client-abc", "views:abc") == "already"
    assert store.balance("client-abc") == 0

    # A second build cannot spend the same credit twice.
    with pytest.raises(payments.InsufficientCredits):
        billing.reserve("client-abc", "views:def")

    # Failed generation refunds the reservation exactly once.
    billing.release("views:abc")
    billing.release("views:abc")
    assert store.balance("client-abc") == 1


def test_disabled_billing_never_moves_credits(store, monkeypatch):
    monkeypatch.setenv("SF_BILLING_ENFORCE", "0")
    billing = payments.Billing(store)
    assert billing.reserve("client-abc", "views:abc") == "disabled"
    billing.release("views:abc")
    assert store.balance("client-abc") == 0


def test_mock_order_grants_credits_once(store, monkeypatch):
    monkeypatch.setenv("SF_PAYMENT_PROVIDER", "mock")
    monkeypatch.setenv("SF_TRIAL_CREDITS", "0")

    order = payments.create_order(store, "client-abc", "starter")
    assert order["status"] == "pending"
    assert order["provider"] == "mock"
    assert order["credits"] == 3

    store.mark_order_paid(order["id"], "mock-1")
    store.mark_order_paid(order["id"], "mock-1")
    assert store.balance("client-abc") == 3

    paid = store.get_order(order["id"])
    assert paid["status"] == "paid"
    assert paid["paid_at"] is not None


def test_alipay_sign_and_verify(keypair):
    private, public = keypair
    params = {
        "app_id": "2026000000000000",
        "method": "alipay.trade.precreate",
        "charset": "utf-8",
        "biz_content": '{"out_trade_no":"abc","total_amount":"29.00"}',
    }
    params["sign"] = payments.alipay_sign(params, private)
    params["sign_type"] = "RSA2"
    assert payments.alipay_verify(params, public)
    params["total_amount"] = "0.01"
    assert not payments.alipay_verify(params, public)


def test_alipay_notify_settles_order(store, monkeypatch, keypair):
    private, public = keypair
    monkeypatch.setenv("SF_PAYMENT_PROVIDER", "alipay")
    monkeypatch.setenv("SF_ALIPAY_APP_ID", "2026000000000000")
    monkeypatch.setenv("SF_ALIPAY_PUBLIC_KEY", public)
    monkeypatch.setenv("SF_ALIPAY_APP_PRIVATE_KEY", private)
    monkeypatch.setenv("SF_TRIAL_CREDITS", "0")

    order = store.create_order(
        order_id="order-1",
        client_id="client-abc",
        plan="starter",
        credits=3,
        amount_cents=2900,
        currency="CNY",
        provider="alipay",
        expires_at=time.time() + 600,
    )
    assert order is not None

    form = {
        "app_id": "2026000000000000",
        "out_trade_no": "order-1",
        "trade_no": "2026112822001",
        "trade_status": "TRADE_SUCCESS",
        "total_amount": "29.00",
    }
    form["sign"] = payments.alipay_sign(form, private)
    form["sign_type"] = "RSA2"

    billing = payments.Billing(store)
    ok, reply = payments.alipay_notify(billing, form)
    assert ok and reply == "success"
    assert store.get_order("order-1")["status"] == "paid"
    assert store.balance("client-abc") == 3

    # Replaying the same callback must not add credits again.
    ok, _ = payments.alipay_notify(billing, form)
    assert ok
    assert store.balance("client-abc") == 3


def test_alipay_notify_rejects_amount_mismatch(store, monkeypatch, keypair):
    private, public = keypair
    monkeypatch.setenv("SF_PAYMENT_PROVIDER", "alipay")
    monkeypatch.setenv("SF_ALIPAY_APP_ID", "2026000000000000")
    monkeypatch.setenv("SF_ALIPAY_PUBLIC_KEY", public)
    monkeypatch.setenv("SF_ALIPAY_APP_PRIVATE_KEY", private)
    monkeypatch.setenv("SF_TRIAL_CREDITS", "0")
    store.create_order(
        order_id="order-2",
        client_id="client-abc",
        plan="starter",
        credits=3,
        amount_cents=2900,
        currency="CNY",
        provider="alipay",
        expires_at=time.time() + 600,
    )
    form = {
        "app_id": "2026000000000000",
        "out_trade_no": "order-2",
        "trade_status": "TRADE_SUCCESS",
        "total_amount": "0.01",
    }
    form["sign"] = payments.alipay_sign(form, private)
    form["sign_type"] = "RSA2"
    ok, _ = payments.alipay_notify(payments.Billing(store), form)
    assert not ok
    assert store.balance("client-abc") == 0


def test_stripe_signature_and_webhook(store, monkeypatch):
    secret = "whsec_test_123"
    monkeypatch.setenv("SF_PAYMENT_PROVIDER", "stripe")
    monkeypatch.setenv("STRIPE_SECRET_KEY", "sk_test_123")
    monkeypatch.setenv("STRIPE_WEBHOOK_SECRET", secret)
    monkeypatch.setenv("SF_TRIAL_CREDITS", "0")

    store.create_order(
        order_id="order-3",
        client_id="client-abc",
        plan="standard",
        credits=12,
        amount_cents=9900,
        currency="CNY",
        provider="stripe",
        expires_at=time.time() + 600,
    )
    payload = (
        b'{"type":"checkout.session.completed","data":{"object":'
        b'{"id":"cs_test_1","payment_status":"paid","amount_total":9900,'
        b'"client_reference_id":"order-3","metadata":{"order_id":"order-3"}}}}'
    )
    timestamp = int(time.time())
    signature = hmac.new(
        secret.encode(), f"{timestamp}.".encode() + payload, hashlib.sha256
    ).hexdigest()
    header = f"t={timestamp},v1={signature}"

    assert payments.stripe_verify(payload, header, secret)
    assert not payments.stripe_verify(payload, header, "wrong")

    ok, reply = payments.stripe_webhook(payments.Billing(store), payload, header)
    assert ok and reply == "ok"
    assert store.balance("client-abc") == 12
    # Duplicate webhook delivery stays idempotent.
    payments.stripe_webhook(payments.Billing(store), payload, header)
    assert store.balance("client-abc") == 12
