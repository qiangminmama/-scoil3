from fastapi import FastAPI
from fastapi.testclient import TestClient

from app import payments, site_config
from app.admin_routes import build_admin_router
from app.store import Store


def _client(store: Store, monkeypatch) -> TestClient:
    monkeypatch.setenv("SF_ADMIN_PASSWORD", "s3cret-pass")
    app = FastAPI()
    app.include_router(build_admin_router(store))
    return TestClient(app)


def test_admin_auth_and_settings_flow(database_url, monkeypatch):
    store = Store()
    client = _client(store, monkeypatch)
    monkeypatch.setenv("SF_TRIAL_CREDITS", "1")

    assert client.get("/api/admin/plans").status_code == 401
    assert client.post("/api/admin/login", json={"password": "wrong"}).status_code == 401
    assert client.post("/api/admin/login", json={"password": "s3cret-pass"}).status_code == 200
    assert client.get("/api/admin/me").json()["ok"] is True

    # Defaults match the built-in catalog until edited.
    assert [p["id"] for p in client.get("/api/admin/plans").json()["plans"]] == [
        "starter", "standard", "studio",
    ]

    res = client.put("/api/admin/plans", json={"plans": [
        {"id": "mini", "name": "小包", "credits": 2, "amount_cents": 199,
         "note": "测试", "highlight": True},
    ]})
    assert res.status_code == 200
    assert payments.plan_catalog(store)[0]["amount_cents"] == 199
    assert payments.plan_catalog(store)[0]["price"] == "1.99"
    assert payments.plans(store)[0].credits == 2

    res = client.put("/api/admin/quality", json={"quality": {
        "high": {"decimate": 2500000, "normal": 4096, "upsample": 1920,
                 "steps": {"12": 30}, "label": "超清"},
    }})
    assert res.status_code == 200
    params = site_config.quality_params(store, "high")
    assert params["decimate"] == 2_500_000
    assert params["upsample"] == 1920
    assert params["steps"]["12"] == 30
    assert client.get("/api/quality").json()["tiers"]["high"]["label"] == "超清"

    res = client.put("/api/admin/site", json={"site": {"trial_credits": 3}})
    assert res.status_code == 200
    assert payments.trial_credits(store) == 3

    assert client.put("/api/admin/plans", json={"plans": []}).status_code == 422


def test_gallery_hidden_and_featured(database_url, monkeypatch):
    store = Store()
    client = _client(store, monkeypatch)
    assert client.post("/api/admin/login", json={"password": "s3cret-pass"}).status_code == 200

    plain = store.submit("pixal-v1:aaa:standard", "user:1")
    hidden = store.submit("pixal-v1:bbb:standard", "user:1")
    featured = store.submit("pixal-v1:ccc:standard", "user:1")
    for job, status in ((plain, "completed"), (hidden, "completed"), (featured, "completed")):
        assert store.claim()["id"] == job["id"]
        store.finish(job["id"], result={"status": "completed"})

    assert client.patch(f"/api/admin/jobs/{hidden['id']}", json={"hidden": True}).status_code == 200
    res = client.patch(f"/api/admin/jobs/{featured['id']}", json={"featured": True})
    assert res.status_code == 200
    assert res.json()["featured"] is True

    public_ids = [row["id"] for row in store.list_jobs(30)]
    assert hidden["id"] not in public_ids
    assert public_ids[0] == featured["id"]

    admin_ids = [row["id"] for row in store.list_jobs(30, include_hidden=True)]
    assert hidden["id"] in admin_ids

    assert client.delete(f"/api/admin/jobs/{plain['id']}").status_code == 200
    assert store.get(plain["id"]) is None
    assert client.delete(f"/api/admin/jobs/{plain['id']}").status_code == 404
