import hashlib
import hmac
import time

import pytest
from cryptography.hazmat.primitives import serialization
from cryptography.hazmat.primitives.asymmetric import rsa

from app import payments
from app.store import Store


@pytest.fixture()
def store(database_url):
    return Store()


@pytest.fixture()
def keypair():
    key = rsa.generate_private_key(public_exponent=65537, key_size=2048)
    private = key.private_bytes(
        serialization.Encoding.PEM,
        # Python Alipay SDK signs with a PKCS#1 key (Java uses PKCS#8).
        serialization.PrivateFormat.TraditionalOpenSSL,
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

    # Trial credits belong to accounts, never to anonymous browser ids.
    billing.ensure_trial("client-abc")
    assert store.balance("client-abc") == 0

    billing.ensure_trial("user:client-abc")
    billing.ensure_trial("user:client-abc")
    assert store.balance("user:client-abc") == 1

    assert billing.reserve("user:client-abc", "views:abc") == "charged"
    assert store.balance("user:client-abc") == 0
    assert billing.reserve("user:client-abc", "views:abc") == "already"
    assert store.balance("user:client-abc") == 0

    # A second build cannot spend the same credit twice.
    with pytest.raises(payments.InsufficientCredits):
        billing.reserve("user:client-abc", "views:def")

    # Failed generation refunds the reservation exactly once.
    billing.release("views:abc")
    billing.release("views:abc")
    assert store.balance("user:client-abc") == 1


def test_disabled_billing_never_moves_credits(store, monkeypatch):
    monkeypatch.setenv("SF_BILLING_ENFORCE", "0")
    billing = payments.Billing(store)
    assert billing.reserve("client-abc", "views:abc") == "disabled"
    billing.release("views:abc")
    assert store.balance("client-abc") == 0


def test_mock_provider_is_not_a_payment_channel(store, monkeypatch, tmp_path):
    # "mock" used to hand out credits without money moving. It is gone: the
    # provider list is real channels only, so an explicit mock request is
    # treated as unconfigured and refuses to create an order.
    monkeypatch.setenv("SF_PAYMENT_PROVIDER", "mock")
    monkeypatch.setenv("SF_ALIPAY_SANDBOX_FILE", str(tmp_path / "missing.json"))
    for name in ("SF_ALIPAY_APP_ID", "SF_ALIPAY_APP_PRIVATE_KEY",
                 "SF_ALIPAY_PUBLIC_KEY", "STRIPE_SECRET_KEY"):
        monkeypatch.delenv(name, raising=False)

    assert payments.provider_name() == "unconfigured"
    with pytest.raises(payments.PaymentNotConfigured):
        payments.create_order(store, "client-abc", "starter")


def test_unconfigured_provider_refuses_orders(store, monkeypatch, tmp_path):
    for name in ("SF_PAYMENT_PROVIDER", "SF_ALIPAY_APP_ID", "SF_ALIPAY_APP_PRIVATE_KEY",
                 "SF_ALIPAY_PUBLIC_KEY", "STRIPE_SECRET_KEY"):
        monkeypatch.delenv(name, raising=False)
    monkeypatch.setenv("SF_ALIPAY_SANDBOX_FILE", str(tmp_path / "missing.json"))

    assert payments.provider_name() == "unconfigured"
    with pytest.raises(payments.PaymentNotConfigured):
        payments.create_order(store, "client-abc", "starter")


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


def test_alipay_notify_ignores_refund_and_close_events(store, monkeypatch, keypair):
    private, public = keypair
    monkeypatch.setenv("SF_PAYMENT_PROVIDER", "alipay")
    monkeypatch.setenv("SF_ALIPAY_APP_ID", "2026000000000000")
    monkeypatch.setenv("SF_ALIPAY_PUBLIC_KEY", public)
    monkeypatch.setenv("SF_ALIPAY_APP_PRIVATE_KEY", private)
    monkeypatch.setenv("SF_TRIAL_CREDITS", "0")
    store.create_order(
        order_id="order-4",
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
        "out_trade_no": "order-4",
        "trade_status": "TRADE_SUCCESS",
        "total_amount": "29.00",
        # A refund notice reuses the trade status but is not a payment.
        "out_biz_no": "2026112822001",
        "gmt_refund": "2026-12-14 10:00:00",
        "refund_fee": "29.00",
    }
    form["sign"] = payments.alipay_sign(form, private)
    form["sign_type"] = "RSA2"

    ok, reply = payments.alipay_notify(payments.Billing(store), form)
    assert ok and reply == "success"
    assert store.get_order("order-4")["status"] == "pending"
    assert store.balance("client-abc") == 0


def test_refund_request_no_is_stable_per_attempt():
    order = {"id": "order-5", "amount_cents": 2900}
    first = payments.refund_request_no(order)
    assert first == payments.refund_request_no(order)
    assert first != payments.refund_request_no({"id": "order-5", "amount_cents": 100})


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


def test_charging_again_after_refund(store, monkeypatch):
    monkeypatch.setenv("SF_BILLING_ENFORCE", "1")
    monkeypatch.setenv("SF_TRIAL_CREDITS", "1")
    billing = payments.Billing(store)
    client = "user:client-abc"
    ref = payments.build_ref(client, "pixal-v1", "digest-1")

    billing.ensure_trial(client)
    assert billing.reserve(client, ref) == "charged"
    billing.release(ref)
    assert store.balance(client) == 1
    # A refunded charge is a new attempt, not a free permanent retry.
    assert billing.reserve(client, ref) == "charged"
    assert store.balance(client) == 0


def test_completed_input_marks_retries_free(store, monkeypatch):
    monkeypatch.setenv("SF_BILLING_ENFORCE", "1")
    monkeypatch.setenv("SF_TRIAL_CREDITS", "0")
    assert store.completed_input("pixal-v1", "digest-2") is False

    job = store.submit("pixal-v1:digest-2:fast", "client-abc")
    claimed = store.claim()
    assert claimed is not None and claimed["id"] == job["id"]
    store.finish(job["id"], result={"status": "completed"})

    assert store.completed_input("pixal-v1", "digest-2") is True
    # A rebuild shares the digest and is therefore also covered.
    rebuild = store.rebuild(job["id"])
    assert rebuild["request_key"].startswith("pixal-v1:digest-2:fast:rebuild:")
    assert store.completed_input("pixal-v1", "digest-2") is True
    assert store.completed_input("pixal-v1", "other") is False
