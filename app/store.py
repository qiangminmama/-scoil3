"""Durable queue with atomic claims shared by independent runner processes."""

import json
import sqlite3
import time
import uuid
from pathlib import Path


class Store:
    def __init__(self, root: Path):
        self.root = root
        root.mkdir(parents=True, exist_ok=True)
        self.path = root / "jobs.sqlite"
        with self.connect() as conn:
            conn.execute("""
                CREATE TABLE IF NOT EXISTS jobs (
                    id TEXT PRIMARY KEY, request_key TEXT UNIQUE NOT NULL,
                    status TEXT NOT NULL, created REAL NOT NULL,
                    updated REAL NOT NULL, error TEXT, result TEXT
                )
            """)
            columns = {row["name"] for row in conn.execute("PRAGMA table_info(jobs)")}
            if "progress" not in columns:
                conn.execute("ALTER TABLE jobs ADD COLUMN progress TEXT")
            if "remote_workspace" not in columns:
                conn.execute("ALTER TABLE jobs ADD COLUMN remote_workspace TEXT")
            if "parent_job_id" not in columns:
                conn.execute("ALTER TABLE jobs ADD COLUMN parent_job_id TEXT")
            if "tags" not in columns:
                conn.execute("ALTER TABLE jobs ADD COLUMN tags TEXT NOT NULL DEFAULT ''")
            if "client_id" not in columns:
                conn.execute("ALTER TABLE jobs ADD COLUMN client_id TEXT")
            conn.execute("""
                CREATE TABLE IF NOT EXISTS orders (
                    id TEXT PRIMARY KEY,
                    client_id TEXT NOT NULL,
                    plan TEXT NOT NULL,
                    credits INTEGER NOT NULL,
                    amount_cents INTEGER NOT NULL,
                    currency TEXT NOT NULL,
                    provider TEXT NOT NULL,
                    status TEXT NOT NULL DEFAULT 'pending',
                    provider_order_id TEXT,
                    pay_url TEXT,
                    qr_code TEXT,
                    created REAL NOT NULL,
                    updated REAL NOT NULL,
                    expires_at REAL NOT NULL,
                    paid_at REAL,
                    meta TEXT
                )
            """)
            conn.execute("""
                CREATE INDEX IF NOT EXISTS orders_client ON orders (client_id, created DESC)
            """)
            conn.execute("""
                CREATE TABLE IF NOT EXISTS credit_ledger (
                    id TEXT PRIMARY KEY,
                    client_id TEXT NOT NULL,
                    delta INTEGER NOT NULL,
                    reason TEXT NOT NULL,
                    ref TEXT,
                    created REAL NOT NULL
                )
            """)
            # One grant/charge per (client, reason, ref): retrying a submit or
            # receiving the same payment callback twice can never double-count.
            conn.execute("""
                CREATE UNIQUE INDEX IF NOT EXISTS credit_ledger_once
                ON credit_ledger (client_id, reason, ref) WHERE ref IS NOT NULL
            """)
            conn.execute("""
                CREATE TABLE IF NOT EXISTS credit_charges (
                    ref TEXT PRIMARY KEY,
                    client_id TEXT NOT NULL,
                    credits INTEGER NOT NULL,
                    ledger_id TEXT NOT NULL,
                    reason TEXT NOT NULL,
                    created REAL NOT NULL
                )
            """)
            conn.execute("""
                CREATE TABLE IF NOT EXISTS scenes (
                    id TEXT PRIMARY KEY, name TEXT NOT NULL, data TEXT NOT NULL,
                    created REAL NOT NULL, updated REAL NOT NULL
                )
            """)
            conn.execute("""
                CREATE TABLE IF NOT EXISTS inquiries (
                    id TEXT PRIMARY KEY, kind TEXT NOT NULL, name TEXT NOT NULL,
                    email TEXT NOT NULL, plan TEXT, message TEXT NOT NULL,
                    created REAL NOT NULL, status TEXT NOT NULL DEFAULT 'new'
                )
            """)

    def save_inquiry(self, kind: str, name: str, email: str, message: str, plan: str | None = None):
        now = time.time()
        with self.connect() as conn:
            conn.execute(
                "INSERT INTO inquiries (id, kind, name, email, plan, message, created) "
                "VALUES (?, ?, ?, ?, ?, ?, ?)",
                (uuid.uuid4().hex[:20], kind, name.strip()[:120], email.strip()[:200],
                 (plan or "")[:60], message.strip()[:4000], now),
            )

    def list_inquiries(self):
        with self.connect() as conn:
            rows = conn.execute(
                "SELECT * FROM inquiries ORDER BY created DESC LIMIT 200"
            ).fetchall()
            return [dict(r) for r in rows]

    def connect(self):
        conn = sqlite3.connect(self.path, timeout=30)
        conn.row_factory = sqlite3.Row
        return conn

    def set_tags(self, job_id, tags):
        with self.connect() as conn:
            conn.execute(
                "UPDATE jobs SET tags=?, updated=? WHERE id=?",
                (tags, time.time(), job_id),
            )

    def list_scenes(self):
        with self.connect() as conn:
            rows = conn.execute(
                "SELECT * FROM scenes ORDER BY updated DESC LIMIT 100"
            ).fetchall()
            return [dict(r) for r in rows]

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
            cur = conn.execute(
                "UPDATE scenes SET name=?, data=?, updated=? WHERE id=?",
                (name, data_json, time.time(), scene_id),
            )
            if cur.rowcount != 1:
                return None
            row = conn.execute("SELECT * FROM scenes WHERE id=?", (scene_id,)).fetchone()
            return dict(row)

    def delete_scene(self, scene_id):
        with self.connect() as conn:
            return conn.execute(
                "DELETE FROM scenes WHERE id=?", (scene_id,)
            ).rowcount == 1

    def submit(self, request_key: str, client_id: str | None = None):
        now = time.time()
        with self.connect() as conn:
            conn.execute(
                "INSERT OR IGNORE INTO jobs "
                "(id, request_key, status, created, updated, client_id) "
                "VALUES (?, ?, 'queued', ?, ?, ?)",
                (uuid.uuid4().hex, request_key, now, now, client_id),
            )
            return dict(conn.execute("SELECT * FROM jobs WHERE request_key=?", (request_key,)).fetchone())

    # ---- billing -----------------------------------------------------------

    def create_order(self, *, order_id, client_id, plan, credits, amount_cents,
                     currency, provider, expires_at, meta=None):
        now = time.time()
        with self.connect() as conn:
            conn.execute(
                "INSERT INTO orders (id, client_id, plan, credits, amount_cents, currency, "
                "provider, status, created, updated, expires_at, meta) "
                "VALUES (?, ?, ?, ?, ?, ?, ?, 'pending', ?, ?, ?, ?)",
                (order_id, client_id, plan, credits, amount_cents, currency,
                 provider, now, now, expires_at, meta),
            )
        return self.get_order(order_id)

    def update_order_payment(self, order_id, *, pay_url=None, qr_code=None,
                             provider_order_id=None):
        with self.connect() as conn:
            conn.execute(
                "UPDATE orders SET pay_url=?, qr_code=?, provider_order_id=?, updated=? "
                "WHERE id=?",
                (pay_url, qr_code, provider_order_id, time.time(), order_id),
            )
        return self.get_order(order_id)

    def set_order_status(self, order_id, status):
        with self.connect() as conn:
            conn.execute(
                "UPDATE orders SET status=?, updated=? WHERE id=? AND status='pending'",
                (status, time.time(), order_id),
            )
        return self.get_order(order_id)

    def get_order(self, order_id):
        with self.connect() as conn:
            row = conn.execute("SELECT * FROM orders WHERE id=?", (order_id,)).fetchone()
            return dict(row) if row else None

    def list_orders(self, client_id, limit=20):
        with self.connect() as conn:
            rows = conn.execute(
                "SELECT * FROM orders WHERE client_id=? ORDER BY created DESC LIMIT ?",
                (client_id, limit),
            ).fetchall()
            return [dict(row) for row in rows]

    def list_pending_orders(self):
        with self.connect() as conn:
            rows = conn.execute(
                "SELECT * FROM orders WHERE status='pending' ORDER BY created"
            ).fetchall()
            return [dict(row) for row in rows]

    def mark_order_paid(self, order_id, provider_order_id=None):
        """Idempotent: credits are granted in the same transaction as the status flip."""
        with self.connect() as conn:
            conn.execute("BEGIN IMMEDIATE")
            row = conn.execute("SELECT * FROM orders WHERE id=?", (order_id,)).fetchone()
            if row is None or row["status"] != "pending":
                conn.execute("COMMIT")
                return dict(row) if row else None
            now = time.time()
            conn.execute(
                "UPDATE orders SET status='paid', paid_at=?, updated=?, "
                "provider_order_id=COALESCE(?, provider_order_id) WHERE id=?",
                (now, now, provider_order_id, order_id),
            )
            conn.execute(
                "INSERT OR IGNORE INTO credit_ledger (id, client_id, delta, reason, ref, created) "
                "VALUES (?, ?, ?, 'order', ?, ?)",
                (uuid.uuid4().hex, row["client_id"], row["credits"], order_id, now),
            )
            conn.execute("COMMIT")
        return self.get_order(order_id)

    def balance(self, client_id) -> int:
        with self.connect() as conn:
            row = conn.execute(
                "SELECT COALESCE(SUM(delta), 0) AS balance FROM credit_ledger WHERE client_id=?",
                (client_id,),
            ).fetchone()
            return int(row["balance"])

    def ledger(self, client_id, limit=50):
        with self.connect() as conn:
            rows = conn.execute(
                "SELECT * FROM credit_ledger WHERE client_id=? ORDER BY created DESC LIMIT ?",
                (client_id, limit),
            ).fetchall()
            return [dict(row) for row in rows]

    def has_ledger(self, client_id, reason, ref) -> bool:
        with self.connect() as conn:
            row = conn.execute(
                "SELECT 1 FROM credit_ledger WHERE client_id=? AND reason=? AND ref=?",
                (client_id, reason, ref),
            ).fetchone()
            return row is not None

    def charge(self, client_id, credits, reason, ref) -> str:
        """Reserve credits exactly once for ``ref``.

        Returns ``charged``, ``already`` (this ref was paid earlier) or
        ``insufficient``. A negative ledger row and the charge marker commit
        together, so a crash cannot consume credits without recording why.
        """
        with self.connect() as conn:
            conn.execute("BEGIN IMMEDIATE")
            existing = conn.execute(
                "SELECT 1 FROM credit_charges WHERE ref=?", (ref,)
            ).fetchone()
            if existing is not None:
                conn.execute("COMMIT")
                return "already"
            row = conn.execute(
                "SELECT COALESCE(SUM(delta), 0) AS balance FROM credit_ledger WHERE client_id=?",
                (client_id,),
            ).fetchone()
            if int(row["balance"]) < credits:
                conn.execute("COMMIT")
                return "insufficient"
            now = time.time()
            ledger_id = uuid.uuid4().hex
            conn.execute(
                "INSERT INTO credit_ledger (id, client_id, delta, reason, ref, created) "
                "VALUES (?, ?, ?, ?, ?, ?)",
                (ledger_id, client_id, -credits, reason, ref, now),
            )
            conn.execute(
                "INSERT INTO credit_charges (ref, client_id, credits, ledger_id, reason, created) "
                "VALUES (?, ?, ?, ?, ?, ?)",
                (ref, client_id, credits, ledger_id, reason, now),
            )
            conn.execute("COMMIT")
            return "charged"

    def release_charge(self, ref) -> bool:
        """Refund a reservation whose paid action never happened. Idempotent."""
        with self.connect() as conn:
            conn.execute("BEGIN IMMEDIATE")
            row = conn.execute(
                "SELECT * FROM credit_charges WHERE ref=?", (ref,)
            ).fetchone()
            if row is None:
                conn.execute("COMMIT")
                return False
            conn.execute(
                "INSERT OR IGNORE INTO credit_ledger (id, client_id, delta, reason, ref, created) "
                "VALUES (?, ?, ?, 'refund', ?, ?)",
                (uuid.uuid4().hex, row["client_id"], row["credits"],
                 f"refund:{row['ledger_id']}", time.time()),
            )
            conn.execute("DELETE FROM credit_charges WHERE ref=?", (ref,))
            conn.execute("COMMIT")
            return True

    def grant_credits(self, client_id, credits, reason, ref) -> bool:
        """Add credits once per (client, reason, ref)."""
        with self.connect() as conn:
            cur = conn.execute(
                "INSERT OR IGNORE INTO credit_ledger (id, client_id, delta, reason, ref, created) "
                "VALUES (?, ?, ?, ?, ?, ?)",
                (uuid.uuid4().hex, client_id, credits, reason, ref, time.time()),
            )
            return cur.rowcount == 1

    def get(self, job_id):
        with self.connect() as conn:
            row = conn.execute("SELECT * FROM jobs WHERE id=?", (job_id,)).fetchone()
            return dict(row) if row else None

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
                "(id, request_key, status, created, updated, parent_job_id, client_id) "
                "VALUES (?, ?, 'queued', ?, ?, ?, ?)",
                (new_id, request_key, now, now, job_id, source.get("client_id")),
            )
        return self.get(new_id)

    def claim(self, *, local=False):
        with self.connect() as conn:
            conn.execute("BEGIN IMMEDIATE")
            row = conn.execute(
                "SELECT * FROM jobs WHERE status='queued' AND (request_key LIKE 'mvs-local-v1:%') = ? "
                "ORDER BY created LIMIT 1",
                (local,),
            ).fetchone()
            if row is None:
                return None
            conn.execute("UPDATE jobs SET status='running', updated=? WHERE id=?", (time.time(), row["id"]))
            return dict(row)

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
            return conn.execute(
                "UPDATE jobs SET status='canceled', updated=? WHERE id=? AND status='queued'",
                (time.time(), job_id),
            ).rowcount == 1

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
