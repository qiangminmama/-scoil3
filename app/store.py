"""Durable queue, accounts and credits, backed by PostgreSQL.

Set ``SF_DATABASE_URL`` (``postgresql://user:pass@host:5432/db``). Tests can
pass a URL from an embedded server. Everything goes through psycopg 3; there is
no SQLite fallback, so the SQL is written once.

SQL is written with ``?`` placeholders and translated to ``%s`` here, which keeps
the call sites short.
"""

from __future__ import annotations

import json
import os
import time
import uuid
from contextlib import contextmanager
from pathlib import Path

import psycopg
from psycopg.rows import dict_row

_SCHEMA = [
    """CREATE TABLE IF NOT EXISTS jobs (
        id TEXT PRIMARY KEY, request_key TEXT UNIQUE NOT NULL,
        status TEXT NOT NULL, created DOUBLE PRECISION NOT NULL,
        updated DOUBLE PRECISION NOT NULL, error TEXT, result TEXT,
        progress TEXT, remote_workspace TEXT, parent_job_id TEXT,
        tags TEXT NOT NULL DEFAULT '', client_id TEXT
    )""",
    "CREATE INDEX IF NOT EXISTS jobs_by_status ON jobs(status, created)",
    """CREATE TABLE IF NOT EXISTS scenes (
        id TEXT PRIMARY KEY, name TEXT NOT NULL, data TEXT NOT NULL,
        created DOUBLE PRECISION NOT NULL, updated DOUBLE PRECISION NOT NULL
    )""",
    """CREATE TABLE IF NOT EXISTS inquiries (
        id TEXT PRIMARY KEY, kind TEXT NOT NULL, name TEXT NOT NULL,
        email TEXT NOT NULL, plan TEXT, message TEXT NOT NULL,
        created DOUBLE PRECISION NOT NULL, status TEXT NOT NULL DEFAULT 'new'
    )""",
    """CREATE TABLE IF NOT EXISTS orders (
        id TEXT PRIMARY KEY, client_id TEXT NOT NULL, plan TEXT NOT NULL,
        credits INTEGER NOT NULL, amount_cents INTEGER NOT NULL,
        currency TEXT NOT NULL, provider TEXT NOT NULL,
        status TEXT NOT NULL, pay_url TEXT, qr_code TEXT,
        provider_order_id TEXT, provider_trade_no TEXT,
        created DOUBLE PRECISION NOT NULL, expires_at DOUBLE PRECISION NOT NULL,
        paid_at DOUBLE PRECISION
    )""",
    "CREATE INDEX IF NOT EXISTS orders_by_client ON orders(client_id, created)",
    """CREATE TABLE IF NOT EXISTS credit_ledger (
        id TEXT PRIMARY KEY, client_id TEXT NOT NULL, delta INTEGER NOT NULL,
        reason TEXT NOT NULL, ref TEXT NOT NULL DEFAULT '',
        created DOUBLE PRECISION NOT NULL,
        UNIQUE (client_id, reason, ref)
    )""",
    """CREATE TABLE IF NOT EXISTS credit_merges (
        source TEXT PRIMARY KEY, target TEXT NOT NULL,
        credits INTEGER NOT NULL, created DOUBLE PRECISION NOT NULL
    )""",
    """CREATE TABLE IF NOT EXISTS credit_charges (
        ref TEXT PRIMARY KEY, client_id TEXT NOT NULL, credits INTEGER NOT NULL,
        refunded INTEGER NOT NULL DEFAULT 0, created DOUBLE PRECISION NOT NULL
    )""",
    """CREATE TABLE IF NOT EXISTS users (
        id TEXT PRIMARY KEY, email TEXT UNIQUE, name TEXT NOT NULL,
        password_hash TEXT, avatar_url TEXT,
        created DOUBLE PRECISION NOT NULL
    )""",
    """CREATE TABLE IF NOT EXISTS user_identities (
        provider TEXT NOT NULL, subject TEXT NOT NULL, user_id TEXT NOT NULL,
        created DOUBLE PRECISION NOT NULL, PRIMARY KEY (provider, subject)
    )""",
    """CREATE TABLE IF NOT EXISTS sessions (
        token_hash TEXT PRIMARY KEY, user_id TEXT NOT NULL,
        created DOUBLE PRECISION NOT NULL, expires_at DOUBLE PRECISION NOT NULL
    )""",
    """CREATE TABLE IF NOT EXISTS email_tokens (
        id TEXT PRIMARY KEY, user_id TEXT NOT NULL, kind TEXT NOT NULL,
        token_hash TEXT UNIQUE NOT NULL, expires_at DOUBLE PRECISION NOT NULL,
        used INTEGER NOT NULL DEFAULT 0, created DOUBLE PRECISION NOT NULL
    )""",
    "CREATE INDEX IF NOT EXISTS email_tokens_by_user ON email_tokens(user_id, kind)",
    """CREATE TABLE IF NOT EXISTS settings (
        key TEXT PRIMARY KEY, value TEXT NOT NULL, updated DOUBLE PRECISION NOT NULL
    )""",
    """CREATE TABLE IF NOT EXISTS oauth_states (
        state TEXT PRIMARY KEY, provider TEXT NOT NULL,
        created DOUBLE PRECISION NOT NULL
    )""",
]


def database_url() -> str:
    url = (os.environ.get("SF_DATABASE_URL") or "").strip()
    if not url:
        raise RuntimeError("SF_DATABASE_URL is not set (postgresql://user:pass@host:5432/db)")
    return url


class _Cursor:
    """Translate ``?`` placeholders to ``%s`` and hide psycopg's execute chaining."""

    def __init__(self, conn: psycopg.Connection):
        self._conn = conn

    def execute(self, sql: str, params=()):
        return self._conn.execute(sql.replace("?", "%s"), params)


class Store:
    def __init__(self, root: Path | None = None, url: str | None = None):
        """``root`` is kept for call-site compatibility; the database lives at ``url``."""
        self.root = Path(root) if root is not None else None
        self.url = url or database_url()
        if self.root is not None:
            self.root.mkdir(parents=True, exist_ok=True)
        with self.connect() as conn:
            for stmt in _SCHEMA:
                conn.execute(stmt)
            # Existing accounts predate email verification: mark them verified
            # once. The column default stays 0 so new sign-ups must verify.
            exists = conn.execute(
                "SELECT 1 FROM information_schema.columns "
                "WHERE table_name='users' AND column_name='email_verified'"
            ).fetchone()
            if not exists:
                conn.execute(
                    "ALTER TABLE users ADD COLUMN email_verified INTEGER NOT NULL DEFAULT 1"
                )
                conn.execute("ALTER TABLE users ALTER COLUMN email_verified SET DEFAULT 0")

    @contextmanager
    def connect(self):
        """Yields a transactional cursor-like object; commits on success, rolls back on error."""
        with psycopg.connect(self.url, row_factory=dict_row, autocommit=False) as conn:
            try:
                yield _Cursor(conn)
                conn.commit()
            except BaseException:
                conn.rollback()
                raise

    # ------------------------------------------------------------------ #
    # inquiries
    # ------------------------------------------------------------------ #

    def save_inquiry(self, kind: str, name: str, email: str, message: str, plan: str | None = None):
        with self.connect() as conn:
            conn.execute(
                "INSERT INTO inquiries (id, kind, name, email, plan, message, created) "
                "VALUES (?, ?, ?, ?, ?, ?, ?)",
                (uuid.uuid4().hex[:20], kind, name.strip()[:120], email.strip()[:200],
                 (plan or "")[:60], message.strip()[:4000], time.time()),
            )

    def list_inquiries(self):
        with self.connect() as conn:
            return conn.execute("SELECT * FROM inquiries ORDER BY created DESC LIMIT 200").fetchall()

    # ------------------------------------------------------------------ #
    # jobs
    # ------------------------------------------------------------------ #

    def get_setting(self, key: str) -> str | None:
        with self.connect() as conn:
            row = conn.execute("SELECT value FROM settings WHERE key=?", (key,)).fetchone()
        return row["value"] if row else None

    def set_setting(self, key: str, value: str) -> None:
        with self.connect() as conn:
            conn.execute(
                "INSERT INTO settings (key, value, updated) VALUES (?, ?, ?) "
                "ON CONFLICT (key) DO UPDATE SET value=EXCLUDED.value, updated=EXCLUDED.updated",
                (key, value, time.time()),
            )

    def delete_job_row(self, job_id: str) -> bool:
        with self.connect() as conn:
            cur = conn.execute("DELETE FROM jobs WHERE id=?", (job_id,))
            return cur.rowcount == 1

    def set_tags(self, job_id, tags):
        with self.connect() as conn:
            conn.execute("UPDATE jobs SET tags=?, updated=? WHERE id=?", (tags, time.time(), job_id))

    def list_jobs(self, limit: int = 30, include_hidden: bool = False):
        with self.connect() as conn:
            if include_hidden:
                return conn.execute(
                    "SELECT * FROM jobs ORDER BY created DESC LIMIT ?", (int(limit),)
                ).fetchall()
            return conn.execute(
                "SELECT * FROM jobs "
                "WHERE strpos(COALESCE(tags,''), 'hidden') = 0 "
                "ORDER BY CASE WHEN strpos(COALESCE(tags,''), 'featured') > 0 THEN 0 ELSE 1 END, "
                "created DESC LIMIT ?",
                (int(limit),),
            ).fetchall()

    def list_scenes(self):
        with self.connect() as conn:
            return conn.execute("SELECT * FROM scenes ORDER BY updated DESC LIMIT 100").fetchall()

    def save_scene(self, name, data_json):
        now = time.time()
        scene_id = uuid.uuid4().hex[:12]
        with self.connect() as conn:
            conn.execute(
                "INSERT INTO scenes (id, name, data, created, updated) VALUES (?, ?, ?, ?, ?)",
                (scene_id, name, data_json, now, now),
            )
        return {"id": scene_id, "name": name, "data": data_json, "created": now, "updated": now}

    def update_scene(self, scene_id, name, data_json):
        with self.connect() as conn:
            return conn.execute(
                "UPDATE scenes SET name=?, data=?, updated=? WHERE id=? RETURNING *",
                (name, data_json, time.time(), scene_id),
            ).fetchone()

    def delete_scene(self, scene_id):
        with self.connect() as conn:
            cur = conn.execute("DELETE FROM scenes WHERE id=?", (scene_id,))
            return cur.rowcount == 1

    def submit(self, request_key: str, client_id: str | None = None):
        now = time.time()
        with self.connect() as conn:
            conn.execute(
                "INSERT INTO jobs (id, request_key, status, created, updated, client_id) "
                "VALUES (?, ?, 'queued', ?, ?, ?) ON CONFLICT (request_key) DO NOTHING",
                (uuid.uuid4().hex, request_key, now, now, client_id),
            )
            row = conn.execute("SELECT * FROM jobs WHERE request_key=?", (request_key,)).fetchone()
        if row is not None and row["status"] in ("failed", "canceled"):
            # The same input after a failure is a retry: returning the old row
            # would show a stale error instantly instead of running again.
            return self.rebuild(row["id"])
        return row

    def get(self, job_id):
        with self.connect() as conn:
            return conn.execute("SELECT * FROM jobs WHERE id=?", (job_id,)).fetchone()

    def rebuild(self, job_id):
        source = self.get(job_id)
        if source is None:
            return None
        if source["status"] in ("queued", "running"):
            raise ValueError("Active jobs cannot be rebuilt")
        now = time.time()
        new_id = uuid.uuid4().hex
        request_key = f"{source['request_key'].split(':rebuild:', 1)[0]}:rebuild:{new_id}"
        with self.connect() as conn:
            conn.execute(
                "INSERT INTO jobs "
                "(id, request_key, status, created, updated, parent_job_id) "
                "VALUES (?, ?, 'queued', ?, ?, ?)",
                (new_id, request_key, now, now, job_id),
            )
        return self.get(new_id)

    def claim(self):
        """Atomically move the oldest queued job to running.

        ``FOR UPDATE SKIP LOCKED`` lets several runner processes claim at once
        without blocking each other and without handing out the same job twice.
        """
        with self.connect() as conn:
            row = conn.execute(
                "SELECT * FROM jobs WHERE status='queued' ORDER BY created "
                "LIMIT 1 FOR UPDATE SKIP LOCKED"
            ).fetchone()
            if row is None:
                return None
            conn.execute("UPDATE jobs SET status='running', updated=? WHERE id=?",
                         (time.time(), row["id"]))
            return row

    def finish(self, job_id, result=None, error=None):
        with self.connect() as conn:
            conn.execute(
                "UPDATE jobs SET status=?, result=?, error=?, progress=?, updated=? "
                "WHERE id=? AND status='running'",
                ("failed" if error else "completed", json.dumps(result) if result else None,
                 error, json.dumps({"stage": "failed" if error else "completed",
                                    "status": "failed" if error else "completed"}),
                 time.time(), job_id),
            )

    def cancel_queued(self, job_id):
        with self.connect() as conn:
            cur = conn.execute(
                "UPDATE jobs SET status='canceled', updated=? WHERE id=? AND status='queued'",
                (time.time(), job_id),
            )
            return cur.rowcount == 1

    def progress(self, job_id, progress):
        with self.connect() as conn:
            conn.execute(
                "UPDATE jobs SET progress=?, updated=? WHERE id=? AND status='running'",
                (json.dumps(progress), time.time(), job_id),
            )

    def set_remote_workspace(self, job_id, remote_workspace):
        with self.connect() as conn:
            conn.execute(
                "UPDATE jobs SET remote_workspace=?, updated=? WHERE id=?",
                (remote_workspace, time.time(), job_id),
            )

    def resume(self, job_id):
        with self.connect() as conn:
            conn.execute(
                "UPDATE jobs SET status='running', error=NULL, updated=? "
                "WHERE id=? AND status IN ('failed', 'running')",
                (time.time(), job_id),
            )
        return self.get(job_id)

    def attach_external(self, request_key: str, remote_workspace: str, progress=None):
        """Register a computation that was started outside the local queue."""
        now = time.time()
        job_id = uuid.uuid4().hex
        with self.connect() as conn:
            conn.execute(
                "INSERT INTO jobs "
                "(id, request_key, status, created, updated, progress, remote_workspace) "
                "VALUES (?, ?, 'running', ?, ?, ?, ?)",
                (job_id, request_key, now, now,
                 json.dumps(progress or {"stage": "waiting_remote", "status": "running"}),
                 remote_workspace),
            )
        return self.get(job_id)

    # ------------------------------------------------------------------ #
    # orders and credits (see app/payments.py)
    # ------------------------------------------------------------------ #

    def create_order(self, *, order_id: str, client_id: str, plan: str, credits: int,
                     amount_cents: int, currency: str, provider: str, expires_at: float):
        now = time.time()
        with self.connect() as conn:
            conn.execute(
                "INSERT INTO orders (id, client_id, plan, credits, amount_cents, currency, "
                "provider, status, created, expires_at) "
                "VALUES (?, ?, ?, ?, ?, ?, ?, 'pending', ?, ?)",
                (order_id, client_id, plan, int(credits), int(amount_cents), currency,
                 provider, now, float(expires_at)),
            )
        return self.get_order(order_id)

    def get_order(self, order_id: str):
        with self.connect() as conn:
            return conn.execute("SELECT * FROM orders WHERE id=?", (order_id,)).fetchone()

    def list_orders(self, client_id: str, limit: int = 20):
        with self.connect() as conn:
            return conn.execute(
                "SELECT * FROM orders WHERE client_id=? ORDER BY created DESC LIMIT ?",
                (client_id, int(limit)),
            ).fetchall()

    def list_pending_orders(self):
        with self.connect() as conn:
            return conn.execute("SELECT * FROM orders WHERE status='pending'").fetchall()

    def update_order_payment(self, order_id: str, *, pay_url: str | None = None,
                             qr_code: str | None = None, provider_order_id: str | None = None):
        with self.connect() as conn:
            conn.execute(
                "UPDATE orders SET pay_url=COALESCE(?, pay_url), qr_code=COALESCE(?, qr_code), "
                "provider_order_id=COALESCE(?, provider_order_id) WHERE id=?",
                (pay_url, qr_code, provider_order_id, order_id),
            )

    def set_order_status(self, order_id: str, status: str):
        """Only pending orders move to failed/expired; paid is terminal."""
        with self.connect() as conn:
            conn.execute(
                "UPDATE orders SET status=? WHERE id=? AND status='pending'",
                (status, order_id),
            )

    def mark_order_paid(self, order_id: str, trade_no: str | None = None) -> bool:
        """Flip the order to paid and grant its credits in one transaction.

        ``FOR UPDATE`` serialises concurrent callbacks for the same order, so a
        replayed callback sees ``paid`` and returns False.
        """
        with self.connect() as conn:
            row = conn.execute("SELECT * FROM orders WHERE id=? FOR UPDATE", (order_id,)).fetchone()
            if row is None or row["status"] == "paid":
                return False
            now = time.time()
            conn.execute(
                "UPDATE orders SET status='paid', paid_at=?, "
                "provider_trade_no=COALESCE(?, provider_trade_no) WHERE id=?",
                (now, trade_no, order_id),
            )
            conn.execute(
                "INSERT INTO credit_ledger (id, client_id, delta, reason, ref, created) "
                "VALUES (?, ?, ?, 'order', ?, ?) ON CONFLICT DO NOTHING",
                (uuid.uuid4().hex, row["client_id"], int(row["credits"]), order_id, now),
            )
            return True

    def grant_credits(self, client_id: str, amount: int, reason: str, ref: str) -> bool:
        """Idempotent credit grant keyed by (client, reason, ref)."""
        with self.connect() as conn:
            cur = conn.execute(
                "INSERT INTO credit_ledger (id, client_id, delta, reason, ref, created) "
                "VALUES (?, ?, ?, ?, ?, ?) ON CONFLICT DO NOTHING",
                (uuid.uuid4().hex, client_id, int(amount), reason, ref, time.time()),
            )
            return cur.rowcount == 1

    def balance(self, client_id: str) -> int:
        with self.connect() as conn:
            row = conn.execute(
                "SELECT COALESCE(SUM(delta), 0) AS total FROM credit_ledger WHERE client_id=?",
                (client_id,),
            ).fetchone()
            return int(row["total"])

    def completed_input(self, kind: str, digest: str) -> bool:
        """True when any job for this exact input finished successfully."""
        pattern = f"{kind}:{digest}%"
        with self.connect() as conn:
            row = conn.execute(
                "SELECT 1 FROM jobs WHERE status='completed' AND request_key LIKE ? LIMIT 1",
                (pattern,),
            ).fetchone()
        return row is not None

    def ledger(self, client_id: str, limit: int = 20):
        with self.connect() as conn:
            return conn.execute(
                "SELECT id, delta, reason, ref, created FROM credit_ledger "
                "WHERE client_id=? ORDER BY created DESC LIMIT ?",
                (client_id, int(limit)),
            ).fetchall()

    def charge(self, client_id: str, credits: int, reason: str, ref: str) -> str:
        """Charge ``ref`` once. Returns charged, already, or insufficient.

        The client's ledger row is locked first so two concurrent charges cannot
        both pass the balance check.
        """
        with self.connect() as conn:
            conn.execute("SELECT pg_advisory_xact_lock(hashtext(?))", (client_id,))
            existing = conn.execute(
                "SELECT refunded FROM credit_charges WHERE ref=?", (ref,)
            ).fetchone()
            if existing is not None and not existing["refunded"]:
                return "already"
            total = conn.execute(
                "SELECT COALESCE(SUM(delta), 0) AS total FROM credit_ledger WHERE client_id=?",
                (client_id,),
            ).fetchone()["total"]
            if total < credits:
                return "insufficient"
            now = time.time()
            if existing is not None:
                # Refunded earlier: this is a new attempt, charge it again.
                conn.execute(
                    "UPDATE credit_charges SET refunded=0, created=? WHERE ref=?", (now, ref)
                )
            else:
                conn.execute(
                    "INSERT INTO credit_charges (ref, client_id, credits, refunded, created) "
                    "VALUES (?, ?, ?, 0, ?)",
                    (ref, client_id, int(credits), now),
                )
            # The ledger is unique per (client, reason, ref); a refunded ref can
            # be charged again, so each attempt gets its own ledger row.
            conn.execute(
                "INSERT INTO credit_ledger (id, client_id, delta, reason, ref, created) "
                "VALUES (?, ?, ?, ?, ?, ?) ON CONFLICT DO NOTHING",
                (uuid.uuid4().hex, client_id, -int(credits), reason,
                 f"{ref}#{uuid.uuid4().hex[:8]}", now),
            )
            return "charged"

    def merge_client(self, source: str, target: str) -> int:
        """Move an anonymous browser's credits into the signed-in account once."""
        if not source or source == target:
            return 0
        with self.connect() as conn:
            conn.execute("SELECT pg_advisory_xact_lock(hashtext(?))", (source,))
            if conn.execute(
                "SELECT 1 FROM credit_merges WHERE source=?", (source,)
            ).fetchone():
                return 0
            total = conn.execute(
                "SELECT COALESCE(SUM(delta), 0) AS total FROM credit_ledger WHERE client_id=?",
                (source,),
            ).fetchone()["total"]
            total = int(total)
            now = time.time()
            if total > 0:
                conn.execute(
                    "INSERT INTO credit_ledger (id, client_id, delta, reason, ref, created) "
                    "VALUES (?, ?, ?, 'merge', ?, ?) ON CONFLICT DO NOTHING",
                    (uuid.uuid4().hex, target, total, f"from:{source}", now),
                )
                conn.execute(
                    "INSERT INTO credit_ledger (id, client_id, delta, reason, ref, created) "
                    "VALUES (?, ?, ?, 'merge-out', ?, ?) ON CONFLICT DO NOTHING",
                    (uuid.uuid4().hex, source, -total, f"to:{target}", now),
                )
            conn.execute(
                "INSERT INTO credit_merges (source, target, credits, created) "
                "VALUES (?, ?, ?, ?) ON CONFLICT DO NOTHING",
                (source, target, total, now),
            )
            return total

    def release_charge(self, ref: str) -> bool:
        """Refund a charge exactly once."""
        with self.connect() as conn:
            row = conn.execute(
                "SELECT * FROM credit_charges WHERE ref=? AND refunded=0 FOR UPDATE", (ref,)
            ).fetchone()
            if row is None:
                return False
            conn.execute("UPDATE credit_charges SET refunded=1 WHERE ref=?", (ref,))
            conn.execute(
                "INSERT INTO credit_ledger (id, client_id, delta, reason, ref, created) "
                "VALUES (?, ?, ?, 'refund', ?, ?) ON CONFLICT DO NOTHING",
                (uuid.uuid4().hex, row["client_id"], int(row["credits"]),
                 f"{ref}#{uuid.uuid4().hex[:8]}", time.time()),
            )
            return True

    # ------------------------------------------------------------------ #
    # accounts: email/password and OAuth identities (see app/auth.py)
    # ------------------------------------------------------------------ #

    def create_user(self, *, user_id: str, name: str, email: str | None,
                    password_hash: str | None, avatar_url: str | None = None):
        with self.connect() as conn:
            conn.execute(
                "INSERT INTO users (id, email, name, password_hash, avatar_url, created) "
                "VALUES (?, ?, ?, ?, ?, ?)",
                (user_id, email, name[:80], password_hash, avatar_url, time.time()),
            )
        return self.get_user(user_id)

    def get_user(self, user_id: str):
        with self.connect() as conn:
            return conn.execute("SELECT * FROM users WHERE id=?", (user_id,)).fetchone()

    def get_user_by_email(self, email: str):
        with self.connect() as conn:
            return conn.execute("SELECT * FROM users WHERE email=?", (email,)).fetchone()

    def get_identity(self, provider: str, subject: str):
        with self.connect() as conn:
            row = conn.execute(
                "SELECT user_id FROM user_identities WHERE provider=? AND subject=?",
                (provider, subject),
            ).fetchone()
            return row["user_id"] if row else None

    def set_email_verified(self, user_id: str) -> None:
        with self.connect() as conn:
            conn.execute("UPDATE users SET email_verified=1 WHERE id=?", (user_id,))

    def update_password(self, user_id: str, password_hash: str) -> None:
        with self.connect() as conn:
            conn.execute("UPDATE users SET password_hash=? WHERE id=?", (password_hash, user_id))

    def delete_sessions_for_user(self, user_id: str) -> None:
        with self.connect() as conn:
            conn.execute("DELETE FROM sessions WHERE user_id=?", (user_id,))

    def email_token_age(self, user_id: str, kind: str) -> float:
        with self.connect() as conn:
            row = conn.execute(
                "SELECT created FROM email_tokens WHERE user_id=? AND kind=? "
                "ORDER BY created DESC LIMIT 1",
                (user_id, kind),
            ).fetchone()
            return float(row["created"]) if row else 0.0

    def create_email_token(self, user_id: str, kind: str, token_hash: str, ttl: float) -> None:
        now = time.time()
        with self.connect() as conn:
            conn.execute(
                "INSERT INTO email_tokens (id, user_id, kind, token_hash, expires_at, used, created) "
                "VALUES (?, ?, ?, ?, ?, 0, ?)",
                (uuid.uuid4().hex, user_id, kind, token_hash, now + ttl, now),
            )

    def consume_email_token(self, token_hash: str, kind: str) -> str | None:
        """Return the user id for a valid unused token, marking it used."""
        now = time.time()
        with self.connect() as conn:
            row = conn.execute(
                "SELECT * FROM email_tokens WHERE token_hash=? AND kind=? FOR UPDATE",
                (token_hash, kind),
            ).fetchone()
            if row is None or row["used"] or float(row["expires_at"]) <= now:
                return None
            conn.execute("UPDATE email_tokens SET used=1 WHERE id=?", (row["id"],))
            return row["user_id"]

    def providers_for_user(self, user_id: str) -> list[str]:
        with self.connect() as conn:
            rows = conn.execute(
                "SELECT provider FROM user_identities WHERE user_id=? ORDER BY provider",
                (user_id,),
            ).fetchall()
            return [r["provider"] for r in rows]

    def link_identity(self, provider: str, subject: str, user_id: str) -> None:
        with self.connect() as conn:
            conn.execute(
                "INSERT INTO user_identities (provider, subject, user_id, created) "
                "VALUES (?, ?, ?, ?) ON CONFLICT DO NOTHING",
                (provider, subject, user_id, time.time()),
            )

    def create_session(self, token_hash: str, user_id: str, ttl_seconds: int) -> None:
        now = time.time()
        with self.connect() as conn:
            conn.execute(
                "INSERT INTO sessions (token_hash, user_id, created, expires_at) VALUES (?, ?, ?, ?)",
                (token_hash, user_id, now, now + ttl_seconds),
            )

    def user_for_session(self, token_hash: str):
        with self.connect() as conn:
            return conn.execute(
                "SELECT u.* FROM sessions s JOIN users u ON u.id = s.user_id "
                "WHERE s.token_hash=? AND s.expires_at > ?",
                (token_hash, time.time()),
            ).fetchone()

    def delete_session(self, token_hash: str) -> None:
        with self.connect() as conn:
            conn.execute("DELETE FROM sessions WHERE token_hash=?", (token_hash,))

    def save_oauth_state(self, state: str, provider: str) -> None:
        now = time.time()
        with self.connect() as conn:
            conn.execute("DELETE FROM oauth_states WHERE created < ?", (now - 900,))
            conn.execute(
                "INSERT INTO oauth_states (state, provider, created) VALUES (?, ?, ?)",
                (state, provider, now),
            )

    def consume_oauth_state(self, state: str, provider: str) -> bool:
        """One-shot: a state value is valid once and only for 15 minutes."""
        with self.connect() as conn:
            cur = conn.execute(
                "DELETE FROM oauth_states WHERE state=? AND provider=? AND created > ?",
                (state, provider, time.time() - 900),
            )
            return cur.rowcount == 1
