from app.main import public_job


def test_public_job_strips_infrastructure_fields():
    row = {
        "id": "job-1",
        "status": "failed",
        "request_key": "mvs-v1:abc",
        "remote_workspace": "/root/spatialforge-rebuild/jobs/job-1",
        "client_id": "browser-secret",
        "error": "mapping failed in /root/spatialforge-rebuild/jobs/job-1/run.log",
    }

    job = public_job(row)

    assert job["id"] == "job-1"
    assert job["request_key"] == "mvs-v1:abc"
    assert "remote_workspace" not in job
    assert "client_id" not in job
    assert "/root/" not in job["error"]
    assert "<internal>" in job["error"]


def test_public_job_keeps_plain_errors():
    job = public_job({"id": "job-2", "status": "failed", "error": "not enough images"})

    assert job["error"] == "not enough images"
