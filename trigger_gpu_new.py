import json
import sqlite3
import time
import uuid

job_id = uuid.uuid4().hex
key = f"mvs-v1:blended-0909:{job_id}"
conn = sqlite3.connect(r"D:\AI\Scoil3\data\jobs.sqlite")
conn.execute(
    "INSERT INTO jobs (id, request_key, status, created, updated, error, result, progress) "
    "VALUES (?, ?, 'running', ?, ?, NULL, NULL, ?)",
    (job_id, key, time.time(), time.time(),
     json.dumps({"stage": "prepare", "status": "running", "percent": 3})),
)
conn.commit()
print(job_id)
