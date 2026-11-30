"""Independent queue consumer: python -m app.runner [--once]."""

import argparse
import json
import shlex
import time
from pathlib import Path

from app.main import ROOT, store
from app.remote import Remote, RemoteError


def snapshot(remote, workspace):
    # A short SSH call observes the computation; its lifetime is independent.
    script = """import json,os,pathlib,time
w=pathlib.Path(%r)
out={}
for name in ('result','progress'):
 try: out[name]=json.loads((w/(name+'.json')).read_text())
 except (FileNotFoundError,json.JSONDecodeError): pass
out['alive']=False
if out.get('progress',{}).get('startedAt'):
 out['progress']['elapsedSeconds']=max(0,int(time.time()-out['progress']['startedAt']))
for p in pathlib.Path('/proc').glob('[0-9]*/cmdline'):
 try:
  if int(p.parent.name)==os.getpid(): continue
  args=p.read_bytes().split(b'\\0')
  for script in ('pipeline.sh','mvs_pipeline.sh','infer.py'):
   suffix=('/'+script).encode()
   if any(a==script.encode() or a.endswith(suffix) for a in args):
    out['alive']=True
 except (OSError,PermissionError): pass
print(json.dumps(out))
""" % workspace
    return json.loads(remote.command("python3 -c " + shlex.quote(script)))


def collect(job, remote, workspace):
    output = ROOT / "outputs" / job["id"]
    output.mkdir(parents=True, exist_ok=True)
    remote.download(f"{workspace}/result.json", output / "manifest.json")
    try:
        remote.download(f"{workspace}/inference.log", output / "inference.log")
    except PermissionError:
        # Windows may keep the previous diagnostic log open while the viewer reads it.
        remote.download(f"{workspace}/inference.log", output / "inference.latest.log")
    manifest = json.loads((output / "manifest.json").read_text())
    if manifest.get("status") != "completed":
        raise RuntimeError(f"Remote computation failed: {manifest}")
    mesh = "mvs/mesh.glb" if job["request_key"].startswith("mvs-v1:") else "output/0/mesh.glb"
    remote.upload(Path(__file__).resolve().parents[1] / "worker/inspect_asset.py",
                  f"{workspace}/inspect_asset.py")
    remote.command(
        f"/root/miniforge3/envs/sf/bin/python {workspace}/inspect_asset.py "
        f"{workspace}/{mesh} {workspace}/quality-report.json", timeout=300,
    )
    remote.download(f"{workspace}/quality-report.json", output / "quality-report.json")
    manifest["geometryReport"] = json.loads((output / "quality-report.json").read_text())
    (output / "manifest.json").write_text(json.dumps(manifest, indent=2), encoding="utf-8")
    if "invalid_geometry" in manifest["geometryReport"]["issues"]:
        raise RuntimeError("Exported GLB has invalid or empty geometry")
    # Large final assets stay remote and are streamed by the API. Avoid making
    # task completion wait for a second full transfer to the local machine.
    return manifest


def monitor(job, remote, workspace):
    failures = 0
    while True:
        try:
            state = snapshot(remote, workspace)
        except RemoteError:
            failures += 1
            store.progress(job["id"], {"stage": "reconnecting", "connectionFailures": failures})
            # Leave a running task recoverable rather than declaring computation failed.
            if failures >= 20:
                raise
            time.sleep(10)
            continue
        failures = 0
        if state.get("result"):
            return collect(job, remote, workspace)
        if not state["alive"]:
            raise RuntimeError("Remote process stopped without result.json; inspect inference.log")
        store.progress(job["id"], state.get("progress", {"stage": "waiting_gpu"}))
        time.sleep(10)


def execute(job, remote):
    job_id = job["id"]
    workspace = job.get("remote_workspace") or f"/root/spatialforge-rebuild/jobs/{job_id}"
    kind, payload = job["request_key"].split(":", 1)
    digest = payload.split(":rebuild:", 1)[0]
    output = ROOT / "outputs" / job_id
    output.mkdir(parents=True, exist_ok=True)
    remote.command(f"mkdir -p {workspace}")
    store.set_remote_workspace(job_id, workspace)
    parent = store.get(job.get("parent_job_id")) if job.get("parent_job_id") else None
    parent_workspace = None
    if parent:
        parent_workspace = parent.get("remote_workspace") or f"/root/spatialforge-rebuild/jobs/{parent['id']}"
    if kind == "mvs-v1":
        local_source = ROOT / "reconstruction-inputs" / f"{digest}.zip"
        if parent_workspace:
            remote.command(
                f"test -f {shlex.quote(parent_workspace + '/source.zip')} && "
                f"cp {shlex.quote(parent_workspace + '/source.zip')} {shlex.quote(workspace + '/source.zip')}"
            )
        elif local_source.is_file():
            remote.upload(local_source, f"{workspace}/source.zip")
        else:
            raise FileNotFoundError("Original reconstruction input is no longer available")
        worker_dir = Path(__file__).resolve().parents[1] / "worker"
        for local_name, remote_name in (
            ("mvs_pipeline.sh", "pipeline.sh"),
            ("embed_texture.py", "embed_texture.py"),
            ("filter_glb_components.py", "filter_glb_components.py"),
            ("orient_glb.py", "orient_glb.py"),
        ):
            local_script = worker_dir / local_name
            if not local_script.is_file():
                raise FileNotFoundError(f"Required MVS worker file is missing: {local_script}")
            remote.upload(local_script, f"{workspace}/{remote_name}")
        remote.command(f"chmod +x {workspace}/pipeline.sh")
        command = f"flock -w 3600 /root/spatialforge-rebuild/gpu.lock {workspace}/pipeline.sh {workspace}"
    else:
        local_source = ROOT / "inputs" / f"{digest}.png"
        if local_source.is_file():
            remote.upload(local_source, f"{workspace}/input.png")
        elif parent_workspace:
            remote.command(
                f"test -f {shlex.quote(parent_workspace + '/input.png')} && "
                f"cp {shlex.quote(parent_workspace + '/input.png')} {shlex.quote(workspace + '/input.png')}"
            )
        else:
            raise FileNotFoundError("Original image input is no longer available")
        remote.upload(Path(__file__).resolve().parents[1] / "worker/infer.py", f"{workspace}/infer.py")
        command = (
            f"flock -w 1800 /root/spatialforge-rebuild/gpu.lock "
            f"/root/miniforge3/envs/triposr/bin/python {workspace}/infer.py --workspace {workspace}"
        )
    try:
        remote.command(
            f"nohup bash -c {shlex.quote(command)} "
            f"> {workspace}/launcher.log 2>&1 < /dev/null &"
        )
        return monitor(job, remote, workspace)
    except Exception:
        # Preserve diagnostics without replacing the original transport failure.
        for name, local in (("result.json", "manifest.json"), ("inference.log", "inference.log")):
            try:
                remote.download(f"{workspace}/{name}", output / local)
            except Exception:
                pass
        raise


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--once", action="store_true")
    parser.add_argument("--resume", help="Observe an existing remote job without uploading or restarting it")
    args = parser.parse_args()
    remote = Remote()
    if args.resume:
        job = store.get(args.resume)
        if not job or job["status"] not in ("running", "failed"):
            raise ValueError("Only an existing running/failed job can be resumed")
        workspace = job.get("remote_workspace") or f"/root/spatialforge-rebuild/jobs/{job['id']}"
        store.set_remote_workspace(job["id"], workspace)
        state = snapshot(remote, workspace)
        if not state.get("alive") and not state.get("result"):
            raise RuntimeError("No live remote process or result to resume")
        store.resume(job["id"])
        try:
            store.finish(job["id"], result=monitor(job, remote, workspace))
        except RemoteError:
            raise
        except Exception as exc:
            store.finish(job["id"], error=str(exc))
            raise
        return
    while True:
        job = store.claim()
        if job:
            try:
                store.finish(job["id"], result=execute(job, remote))
            except RemoteError:
                # Transport failure is not evidence that remote compute failed.
                raise
            except Exception as exc:
                store.finish(job["id"], error=str(exc))
        if args.once:
            return
        time.sleep(2)


if __name__ == "__main__":
    main()
