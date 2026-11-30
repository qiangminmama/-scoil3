import json
import os
import sqlite3
import subprocess
import sys
import time

job_id = sys.argv[1]
ws = f"/root/spatialforge-rebuild/jobs/{job_id}"
db = r"D:\AI\Scoil3\data\jobs.sqlite"
plink = r"C:\Program Files\PuTTY\plink.exe"
host = os.environ.get("SF_REMOTE_HOST", "ip.fz8.suanlix.cn")
port = os.environ.get("SF_REMOTE_PORT", "17348")
hostkey = os.environ.get("SF_REMOTE_HOSTKEY", "SHA256:6sBj5Bm3V+zlayoAtgH2/LgsyfYSatpQt8i1W4TwX2Q")
password = os.environ.get("SF_REMOTE_PASSWORD", "")
if not password:
    raise SystemExit("SF_REMOTE_PASSWORD is required")
command = (
    f"cat {ws}/progress.json 2>/dev/null; echo __RESULT__; "
    f"cat {ws}/result.json 2>/dev/null"
)
while True:
    try:
        out = subprocess.run(
            [plink, "-ssh", "-batch", "-hostkey", hostkey, "-P", port, "-l", "root",
             "-pw", password, host, command],
            capture_output=True, text=True, timeout=30,
        ).stdout
        progress_text, _, result_text = out.partition("__RESULT__")
        progress = json.loads(progress_text.strip()) if progress_text.strip() else {}
        result = json.loads(result_text.strip()) if result_text.strip() else None
        conn = sqlite3.connect(db)
        if result:
            status = "completed" if result.get("status") == "completed" else "failed"
            conn.execute(
                "UPDATE jobs SET status=?, result=?, error=?, progress=?, updated=? WHERE id=?",
                (status, json.dumps(result) if status == "completed" else None,
                 None if status == "completed" else json.dumps(result),
                 json.dumps({"stage": "completed" if status == "completed" else "failed",
                             "status": status, "percent": 100 if status == "completed" else 0}),
                 time.time(), job_id),
            )
            conn.commit()
            print("finished", status, flush=True)
            break
        if progress:
            if progress.get("startedAt"):
                progress["elapsedSeconds"] = max(0, int(time.time() - progress["startedAt"]))
            conn.execute("UPDATE jobs SET progress=?, updated=? WHERE id=?",
                         (json.dumps(progress), time.time(), job_id))
            conn.commit()
            print("progress", progress.get("stage"), flush=True)
        time.sleep(10)
    except Exception as exc:
        print("monitor error", exc, flush=True)
        time.sleep(10)
