import json
import sqlite3
import time

path = r"D:\AI\Scoil3\data\jobs.sqlite"
job_id = "148ffe71ec7e44fea307edf34e234e5b"
result = {
    "schemaVersion": 1,
    "qualityTier": "mvs-candidate",
    "qualityStatus": "needs_review",
    "model": "COLMAP+OpenMVS",
    "execution": "remote",
    "mesh": "mesh.glb",
    "scaleCalibrated": False,
    "ueValidated": False,
    "collision": None,
    "lods": [],
    "status": "completed",
}
conn = sqlite3.connect(path)
conn.execute(
    "UPDATE jobs SET status='completed', result=?, error=NULL, progress=?, updated=? WHERE id=?",
    (json.dumps(result), json.dumps({"stage": "completed", "status": "completed", "percent": 100}),
     time.time(), job_id),
)
conn.commit()
print(conn.execute("SELECT id,status FROM jobs WHERE id=?", (job_id,)).fetchone())
