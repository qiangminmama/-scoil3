import pytest
from fastapi import FastAPI
from fastapi.testclient import TestClient

from app import auth
from app.billing_routes import build_billing_router, install_error_handlers
from app.store import Store


@pytest.fixture()
def client(database_url, monkeypatch):
    monkeypatch.setenv("SF_TRIAL_CREDITS", "1")
    monkeypatch.setenv("SF_BILLING_ENFORCE", "1")
    monkeypatch.delenv("GITHUB_CLIENT_ID", raising=False)
    monkeypatch.delenv("GITHUB_CLIENT_SECRET", raising=False)
    store = Store()
    app = FastAPI()
    app.include_router(build_billing_router(store))
    install_error_handlers(app)
    return TestClient(app), store


def test_register_login_logout(client):
    http, _ = client
    r = http.post("/api/auth/register", json={"email": "Ann@Example.com", "password": "correct-horse"})
    assert r.status_code == 201
    assert r.json()["user"]["email"] == "ann@example.com"
    assert "sf_session" in r.cookies

    me = http.get("/api/auth/me").json()
    assert me["user"]["email"] == "ann@example.com"

    http.post("/api/auth/logout")
    assert http.get("/api/auth/me").json()["user"] is None

    assert http.post("/api/auth/login", json={"email": "ann@example.com", "password": "wrong-pass1"}).status_code == 401
    ok = http.post("/api/auth/login", json={"email": "ann@example.com", "password": "correct-horse"})
    assert ok.status_code == 200


def test_duplicate_email_and_short_password_rejected(client):
    http, _ = client
    assert http.post("/api/auth/register", json={"email": "b@example.com", "password": "long-enough"}).status_code == 201
    assert http.post("/api/auth/register", json={"email": "b@example.com", "password": "long-enough"}).status_code == 409
    assert http.post("/api/auth/register", json={"email": "c@example.com", "password": "short"}).status_code == 422


def test_password_is_hashed_not_stored_plain(client):
    http, store = client
    http.post("/api/auth/register", json={"email": "d@example.com", "password": "secret-pass"})
    stored = store.get_user_by_email("d@example.com")["password_hash"]
    assert stored.startswith("scrypt$")
    assert "secret-pass" not in stored
    assert auth.verify_password("secret-pass", stored)


def test_session_token_stored_only_as_hash(client, tmp_path):
    http, store = client
    token = http.post("/api/auth/register", json={"email": "e@example.com", "password": "secret-pass"}).cookies["sf_session"]
    assert store.user_for_session(token) is None  # raw token is not a key
    assert store.user_for_session(auth._token_hash(token)) is not None


def test_credits_follow_logged_in_account(client):
    http, store = client
    anon = {"X-SF-Client": "anon-client-001"}
    # Anonymous browsers never receive trial credits.
    assert http.get("/api/billing/me", headers=anon).json()["credits"] == 0

    # Credits bought while signed out are folded into the account at sign-in.
    store.grant_credits("anon-client-001", 3, "order", "anon-order-1")
    http.post("/api/auth/register",
              json={"email": "f@example.com", "password": "secret-pass"},
              headers=anon)
    user = store.get_user_by_email("f@example.com")
    me = http.get("/api/billing/me").json()
    assert me["credits"] == 4  # 3 merged + 1 account trial
    assert store.balance(f"user:{user['id']}") == 4
    # The browser balance is emptied and cannot be merged twice.
    assert store.balance("anon-client-001") == 0
    http.post("/api/auth/login",
              json={"email": "f@example.com", "password": "secret-pass"},
              headers=anon)
    assert http.get("/api/billing/me").json()["credits"] == 4


def test_github_disabled_returns_503(client):
    http, _ = client
    assert http.get("/api/auth/github/login", follow_redirects=False).status_code == 503
    assert http.get("/api/auth/me").json()["github"] is False


def test_github_state_is_one_shot(client):
    _, store = client
    store.save_oauth_state("state-1", "github")
    assert store.consume_oauth_state("state-1", "github") is True
    assert store.consume_oauth_state("state-1", "github") is False


def test_github_callback_rejects_unknown_state(client, monkeypatch):
    http, _ = client
    monkeypatch.setenv("GITHUB_CLIENT_ID", "cid")
    monkeypatch.setenv("GITHUB_CLIENT_SECRET", "csec")
    r = http.get("/api/auth/github/callback?code=x&state=forged", follow_redirects=False)
    assert r.status_code == 307 or r.status_code == 302
    assert "auth=failed" in r.headers["location"]
    assert "sf_session" not in r.cookies


class _FakeResp:
    def __init__(self, status_code=200, payload=None):
        self.status_code = status_code
        self._payload = payload

    def json(self):
        return self._payload


def _fake_github(monkeypatch, *, token="tok", profile=None, emails=None):
    """Replace the GitHub HTTP client; routes by URL so no network is touched."""
    profile = profile or {"id": 4242, "login": "octo", "name": "Octo Cat", "avatar_url": "https://a/x.png"}
    emails = emails if emails is not None else [{"email": "octo@example.com", "verified": True, "primary": True}]

    class FakeClient:
        def __init__(self, *a, **kw):
            pass

        def __enter__(self):
            return self

        def __exit__(self, *exc):
            return False

        def post(self, url, **kw):
            assert url == auth.GITHUB_TOKEN
            return _FakeResp(200, {"access_token": token}) if token else _FakeResp(200, {"error": "bad_verification_code"})

        def get(self, url, **kw):
            assert kw["headers"]["Authorization"] == f"Bearer {token}"
            if url.endswith("/user/emails"):
                return _FakeResp(200, emails)
            return _FakeResp(200, profile)

    monkeypatch.setattr(auth.httpx, "Client", FakeClient)


def _start_github(http, monkeypatch):
    """Run the real /login route to mint a genuine one-shot state."""
    monkeypatch.setenv("GITHUB_CLIENT_ID", "cid")
    monkeypatch.setenv("GITHUB_CLIENT_SECRET", "csec")
    r = http.get("/api/auth/github/login", follow_redirects=False)
    assert r.status_code == 302
    from urllib.parse import parse_qs, urlparse
    return parse_qs(urlparse(r.headers["location"]).query)["state"][0]


def test_github_login_success_creates_account_and_session(client, monkeypatch):
    http, store = client
    state = _start_github(http, monkeypatch)
    _fake_github(monkeypatch)

    r = http.get(f"/api/auth/github/callback?code=abc&state={state}", follow_redirects=False)
    assert r.status_code == 302
    assert r.headers["location"] == "/pricing?auth=ok"
    assert "sf_session" in r.cookies

    me = http.get("/api/auth/me").json()
    assert me["user"]["email"] == "octo@example.com"
    assert me["user"]["name"] == "Octo Cat"
    assert "github" in me["user"]["providers"]


def test_github_login_reuses_account_for_same_github_user(client, monkeypatch):
    http, store = client
    state = _start_github(http, monkeypatch)
    _fake_github(monkeypatch)
    http.get(f"/api/auth/github/callback?code=abc&state={state}", follow_redirects=False)
    first = store.get_identity("github", "4242")

    http.post("/api/auth/logout")
    state2 = _start_github(http, monkeypatch)
    http.get(f"/api/auth/github/callback?code=def&state={state2}", follow_redirects=False)
    assert store.get_identity("github", "4242") == first


def test_github_unverified_email_does_not_merge_into_existing_account(client, monkeypatch):
    http, store = client
    http.post("/api/auth/register", json={"email": "victim@example.com", "password": "secret-pass"})
    victim = store.get_user_by_email("victim@example.com")

    state = _start_github(http, monkeypatch)
    _fake_github(monkeypatch, emails=[{"email": "victim@example.com", "verified": False, "primary": True}])
    http.get(f"/api/auth/github/callback?code=abc&state={state}", follow_redirects=False)

    linked = store.get_identity("github", "4242")
    assert linked is not None and linked != victim["id"]


def test_github_token_exchange_failure_redirects_failed(client, monkeypatch):
    http, store = client
    state = _start_github(http, monkeypatch)
    _fake_github(monkeypatch, token=None)

    r = http.get(f"/api/auth/github/callback?code=bad&state={state}", follow_redirects=False)
    assert r.status_code == 302
    assert "auth=failed" in r.headers["location"]
    assert "sf_session" not in r.cookies


def test_github_network_error_redirects_failed_not_500(client, monkeypatch):
    import httpx as _httpx

    http, _ = client
    state = _start_github(http, monkeypatch)

    class Boom:
        def __init__(self, *a, **kw):
            raise _httpx.ConnectError("unreachable")

    monkeypatch.setattr(auth.httpx, "Client", Boom)
    r = http.get(f"/api/auth/github/callback?code=abc&state={state}", follow_redirects=False)
    assert r.status_code == 302
    assert "auth=failed" in r.headers["location"]


def test_github_denied_redirects_denied(client):
    http, _ = client
    r = http.get("/api/auth/github/callback?error=access_denied&state=x", follow_redirects=False)
    assert r.status_code == 302
    assert "auth=denied" in r.headers["location"]


def test_email_verification_flow(client, monkeypatch):
    http, store = client
    sent: list[str] = []
    monkeypatch.setenv("SF_SMTP_HOST", "smtp.test")
    monkeypatch.setenv("SF_SMTP_FROM", "Scoil3 <no-reply@test>")
    monkeypatch.setenv("SF_PUBLIC_BASE_URL", "https://example.test")
    monkeypatch.setattr("app.mailer.send", lambda to, subject, text, html=None: sent.append(text))

    r = http.post("/api/auth/register", json={"email": "v@example.com", "password": "secret-pass"})
    assert r.status_code == 201
    assert r.json()["verificationSent"] is True
    assert sent and "/verify?token=" in sent[0]
    user = store.get_user_by_email("v@example.com")
    assert not user["email_verified"]

    token = sent[0].split("token=")[1].split()[0]
    # Opening the link (or a scanner prefetching it) must not consume the token.
    forward = http.get(f"/api/auth/verify?token={token}", follow_redirects=False)
    assert forward.status_code == 302 and "/verify?token=" in forward.headers["location"]
    assert store.get_user_by_email("v@example.com")["email_verified"] == 0

    first = http.post("/api/auth/verify", json={"token": token})
    assert first.status_code == 200
    assert store.get_user_by_email("v@example.com")["email_verified"] == 1

    # Single use: a replayed confirmation is rejected.
    assert http.post("/api/auth/verify", json={"token": token}).status_code == 400


def test_password_reset_invalidates_sessions(client, monkeypatch):
    http, store = client
    sent: list[str] = []
    monkeypatch.setenv("SF_SMTP_HOST", "smtp.test")
    monkeypatch.setenv("SF_SMTP_FROM", "Scoil3 <no-reply@test>")
    monkeypatch.setenv("SF_PUBLIC_BASE_URL", "https://example.test")
    monkeypatch.setattr("app.mailer.send", lambda to, subject, text, html=None: sent.append(text))

    http.post("/api/auth/register", json={"email": "r@example.com", "password": "old-password"})
    sent.clear()
    http.post("/api/auth/password/forgot", json={"email": "r@example.com"})
    assert sent and "/reset?token=" in sent[0]
    token = sent[0].split("reset?token=")[1].split()[0]

    r = http.post("/api/auth/password/reset", json={"token": token, "password": "new-password"})
    assert r.status_code == 200
    assert http.post("/api/auth/login",
                     json={"email": "r@example.com", "password": "old-password"}).status_code == 401
    assert http.post("/api/auth/login",
                     json={"email": "r@example.com", "password": "new-password"}).status_code == 200

    # Reset tokens are single use.
    replay = http.post("/api/auth/password/reset", json={"token": token, "password": "another-pass"})
    assert replay.status_code == 400
