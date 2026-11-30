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

    def submit(self, request_key: str):
        now = time.time()
        with self.connect() as conn:
            conn.execute(
                "INSERT OR IGNORE INTO jobs (id, request_key, status, created, updated) VALUES (?, ?, 'queued', ?, ?)",
                (uuid.uuid4().hex, request_key, now, now),
            )
            return dict(conn.execute("SELECT * FROM jobs WHERE request_key=?", (request_key,)).fetchone())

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
                "(id, request_key, status, created, updated, parent_job_id) "
                "VALUES (?, ?, 'queued', ?, ?, ?)",
                (new_id, request_key, now, now, job_id),
            )
        return self.get(new_id)

    def claim(self):
        with self.connect() as conn:
            conn.execute("BEGIN IMMEDIATE")
            row = conn.execute("SELECT * FROM jobs WHERE status='queued' ORDER BY created LIMIT 1").fetchone()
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
