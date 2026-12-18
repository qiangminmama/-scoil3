"""Shared test setup: a throwaway PostgreSQL for every test that needs a Store.

Uses an external server when ``SF_TEST_DATABASE_URL`` is set (for CI). Otherwise
starts an embedded server with ``pgserver`` (install it locally to run tests).
Each test gets a fresh, empty database so state never leaks between tests.
"""

import os
import uuid

import psycopg
import pytest

_EMBEDDED = {}

# Collection imports app.main, which opens its Store at import time. Point the
# process at a database before any test module is collected.
if not os.environ.get("SF_DATABASE_URL") and not os.environ.get("SF_TEST_DATABASE_URL"):
    import tempfile

    import pgserver

    _boot_dir = tempfile.mkdtemp(prefix="sf-pg-")
    _EMBEDDED["srv"] = pgserver.get_server(_boot_dir, cleanup_mode="stop")
    os.environ["SF_DATABASE_URL"] = _EMBEDDED["srv"].get_uri()


def _server_uri(tmp_path_factory) -> str:
    external = os.environ.get("SF_TEST_DATABASE_URL")
    if external:
        return external
    # Reuse the server started at import time; it is the same URL the app saw.
    return os.environ["SF_DATABASE_URL"]


def _new_database(base_uri: str) -> str:
    """Create a fresh database on the server and return its URL."""
    name = f"t_{uuid.uuid4().hex[:12]}"
    admin = psycopg.connect(base_uri, autocommit=True)
    try:
        admin.execute(f'CREATE DATABASE "{name}"')
    finally:
        admin.close()
    head, _, tail = base_uri.rpartition("/")
    query = ""
    if "?" in tail:
        tail, _, query = tail.partition("?")
        query = "?" + query
    return f"{head}/{name}{query}"


@pytest.fixture()
def database_url(tmp_path_factory, monkeypatch):
    url = _new_database(_server_uri(tmp_path_factory))
    monkeypatch.setenv("SF_DATABASE_URL", url)
    return url


def pytest_sessionfinish(session, exitstatus):
    srv = _EMBEDDED.pop("srv", None)
    if srv is not None:
        srv.cleanup()
