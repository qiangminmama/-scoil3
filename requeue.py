import sqlite3
import time
import json

path = r"D:\AI\Scoil3\data\jobs.sqlite"
conn = sqlite3.connect(path)
conn.execute(
    "UPDATE jobs SET status='queued', result=NULL, error=NULL, progress=?, updated=? WHERE id=?",
    (json.dumps({"stage": "queued", "status": "queued", "percent": 0}),
     time.time(), "88eaa6d032744b4098343a4fe69608a6"),
)
conn.commit()
print(conn.execute("SELECT id,status,progress FROM jobs WHERE id=?", ("88eaa6d032744b4098343a4fe69608a6",)).fetchone())
