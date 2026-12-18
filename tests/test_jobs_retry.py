from app.store import Store


def _fail(store: Store, job_id: str) -> None:
    claimed = store.claim()
    assert claimed is not None and claimed["id"] == job_id
    store.finish(job_id, error="boom")


def test_resubmitting_a_failed_input_requeues_it(database_url):
    store = Store(url=database_url)
    first = store.submit("pixal-v1:abc:fast")
    _fail(store, first["id"])

    again = store.submit("pixal-v1:abc:fast")

    assert again["id"] != first["id"]
    assert again["status"] == "queued"
    assert again["parent_job_id"] == first["id"]
    assert ":rebuild:" in again["request_key"]


def test_resubmitting_a_completed_input_reuses_the_result(database_url):
    store = Store(url=database_url)
    first = store.submit("pixal-v1:def:fast")
    claimed = store.claim()
    assert claimed is not None
    store.finish(first["id"], result={"status": "completed"})

    again = store.submit("pixal-v1:def:fast")

    assert again["id"] == first["id"]
    assert again["status"] == "completed"
