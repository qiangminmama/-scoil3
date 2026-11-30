import json
import sqlite3
import time

path = r"D:\AI\Scoil3\data\jobs.sqlite"
job_id = "88eaa6d032744b4098343a4fe69608a6"
result = {
    "schemaVersion": 1,
    "qualityTier": "mvs-candidate",
    "qualityStatus": "needs_review",
    "model": "COLMAP+OpenMVS",
    "execution": "remote",
    "mesh": "mesh.glb",
    "vertices": 2516037,
    "triangles": 1618350,
    "textureMeshSeconds": 63.604,
    "elapsedSeconds": 489,
    "textureAtlasSize": 8192,
    "gpuOptimizations": [
        "view-selection-lbp",
        "global-seam-cg",
        "batch-local-poisson",
        "patch-containment",
        "atlas-pack-copy-uv",
    ],
    "geometryReport": json.loads(open(
        r"D:\AI\Scoil3\data\outputs\88eaa6d032744b4098343a4fe69608a6\quality-report.json",
        encoding="utf-8",
    ).read()),
    "scaleCalibrated": False,
    "ueValidated": False,
    "collision": None,
    "lods": [],
    "status": "completed",
}
conn = sqlite3.connect(path)
conn.execute(
    "UPDATE jobs SET status='completed', result=?, error=NULL, progress=?, updated=? WHERE id=?",
    (json.dumps(result), json.dumps({"stage": "completed", "status": "completed", "percent": 100,
                                     "elapsedSeconds": 489}), time.time(), job_id),
)
conn.commit()
print(conn.execute("SELECT id,status,progress FROM jobs WHERE id=?", (job_id,)).fetchone())
