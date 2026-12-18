"""Independent queue consumer: python -m app.runner [--once]."""

import argparse
import json
import os
import shlex
import threading
import time
from pathlib import Path

from app.main import ROOT, store
from app.payments import Billing, build_ref
from app.remote import Remote, RemoteError

# With direct delivery configured the GPU host serves the GLBs itself, so the
# runner only keeps small artifacts (manifest, log, quality report) on the API.
DIRECT_ASSETS = bool(os.environ.get("SF_ASSET_BASE", "").strip())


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
  for script in ('pipeline.sh','mvs_pipeline.sh','infer.py','pixal_job.py','rig_job.py'):
   suffix=('/'+script).encode()
   if any(a==script.encode() or a.endswith(suffix) for a in args):
     if str(w).encode() in b' '.join(args):
      out['alive']=True
 except (OSError,PermissionError): pass
try:
 tail=(w/'inference.log').read_bytes()[-20000:].decode('utf-8','replace')
 out['logTail']=tail
except OSError: pass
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
    except Exception:
        pass
    manifest = json.loads((output / "manifest.json").read_text())
    if manifest.get("status") != "completed":
        raise RuntimeError(f"Remote computation failed: {manifest}")
    if job["request_key"].startswith("rig-v1:"):
        # Auto-rig output is a single GLB (served directly from the GPU host
        # when direct assets are enabled); no texture/geometry audit here.
        return manifest
    mesh = (
        "mvs/mesh.glb"
        if job["request_key"].startswith(("mvs-v1:", "pixal-v1:", "pixal-mv-v1:", "pixal-auto-v1:"))
        else "output/0/mesh.glb"
    )
    remote.upload(Path(__file__).resolve().parents[1] / "worker/inspect_asset.py",
                  f"{workspace}/inspect_asset.py")
    remote.command(
        f"/root/miniforge3/envs/sf/bin/python {workspace}/inspect_asset.py "
        f"{workspace}/{mesh} {workspace}/quality-report.json", timeout=300,
    )
    remote.download(f"{workspace}/quality-report.json", output / "quality-report.json")
    if job["request_key"].startswith(("pixal-v1:", "pixal-mv-v1:", "pixal-auto-v1:"))             and not DIRECT_ASSETS:
        # Derived meshes for the light preview, then the full-resolution GLB:
        # the viewer shows the real model, so it must already be local when the
        # job turns "completed" (an on-demand pull would answer 202 instead).
        for extra in ("preview.glb", "lod1.glb", "smart.glb"):
            try:
                remote.download(f"{workspace}/mvs/{extra}", output / extra)
            except Exception:
                pass
        for name in ("mesh-projected.glb", "mesh-projected-lod1.glb",
                     "mesh-projected-preview.glb"):
            try:
                remote.download(f"{workspace}/mvs/{name}", output / name)
            except Exception:
                pass  # projection is optional; the plain mesh still stands
        try:
            remote.download(f"{workspace}/mvs/mesh.glb", output / "mesh.glb")
        except Exception:
            pass  # the API can still pull it on demand
    manifest["geometryReport"] = json.loads((output / "quality-report.json").read_text())
    (output / "manifest.json").write_text(json.dumps(manifest, indent=2), encoding="utf-8")
    if "invalid_geometry" in manifest["geometryReport"]["issues"]:
        raise RuntimeError("Exported GLB has invalid or empty geometry")
    # Large final assets stay remote and are streamed by the API. Avoid making
    # task completion wait for a second full transfer to the local machine.
    return manifest


def monitor(job, remote, workspace):
    failures = 0
    output = ROOT / "outputs" / job["id"]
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
        if state.get("logTail"):
            # Live tail for /api/jobs/{id}/log; collect() replaces it with the
            # full log once the job finishes.
            (output / "inference.log").write_text(state["logTail"], encoding="utf-8")
        store.progress(job["id"], state.get("progress", {"stage": "waiting_gpu"}))
        time.sleep(3)


def refund_if_unbuilt(job) -> None:
    """Refund the input's charge when it never produced a completed model."""
    try:
        client = job.get("client_id")
        if not client:
            return
        kind, payload = job["request_key"].split(":", 1)
        digest = payload.split(":rebuild:", 1)[0].split(":", 1)[0]
        if store.completed_input(kind, digest):
            return
        Billing(store).release(build_ref(client, kind, digest))
    except Exception:
        pass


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
    elif kind in ("pixal-v1", "pixal-mv-v1", "pixal-auto-v1"):
        # Pixal3D on the GPU host: a single photo, a 1×4 turnaround sheet for
        # the multiview variant, or "auto" (SEVA builds the sheet first).
        # The payload carries "<digest>:<quality>"; `digest` above is already
        # stripped of any ":rebuild:<job>" suffix.
        mode = {"pixal-v1": "single", "pixal-mv-v1": "multiview",
                "pixal-auto-v1": "auto"}[kind]
        api_file = "pixal3d_mv_api.json" if mode != "single" else "pixal3d_api.json"
        digest, _, quality = digest.partition(":")
        quality = quality or "standard"
        local_source = ROOT / "inputs" / f"{digest}.png"
        if not local_source.is_file():
            raise FileNotFoundError("Original image input is no longer available")
        remote.upload(local_source, f"{workspace}/input.png")
        worker_dir = Path(__file__).resolve().parents[1] / "worker"
        for local_name, remote_name in (
            ("pixal_job.py", "pixal_job.py"),
            (api_file, api_file),
            ("build_lods.py", "build_lods.py"),
            ("project_texture.py", "project_texture.py"),
            ("face_box.py", "face_box.py"),
            ("filter_glb_components.py", "filter_glb_components.py"),
            ("inspect_asset.py", "inspect_asset.py"),
            ("render_thumb.py", "render_thumb.py"),
            ("sr_enhance.py", "sr_enhance.py"),
            ("smart_mesh.py", "smart_mesh.py"),
        ):
            script = worker_dir / local_name
            if not script.is_file():
                raise FileNotFoundError(f"Required Pixal3D worker file is missing: {script}")
            remote.upload(script, f"{workspace}/{remote_name}")
        quality_arg = ""
        try:
            from app import site_config

            params = site_config.quality_params(store, quality)
            if params:
                spec_path = output / "quality-spec.json"
                spec_path.write_text(json.dumps(params), encoding="utf-8")
                remote.upload(spec_path, f"{workspace}/quality-spec.json")
                quality_arg = f" --quality-spec {workspace}/quality-spec.json"
        except Exception:
            pass
        command = (
            f"flock -w 3600 /root/spatialforge-rebuild/gpu.lock "
            # The ComfyUI venv is the only interpreter on the host with
            # aiohttp, which /ws progress needs; system python3 lacks it.
            f"{os.environ.get('SF_PIXAL_PYTHON', '/opt/wm-data/comfy/venv/bin/python')} "
            f"{workspace}/pixal_job.py --image {workspace}/input.png "
            f"--api {workspace}/{api_file} --workspace {workspace} "
            f"--mode {mode} "
            f"--quality {shlex.quote(quality)} --lods {workspace}/build_lods.py "
            f"--log {workspace}/inference.log{quality_arg}"
        )
    elif kind == "rig-v1":
        # Auto-rig + preset animations for an already completed model.
        source_id = digest.strip()
        source = store.get(source_id)
        if source is None:
            raise ValueError("Source job for rigging was not found")
        source_kind = source["request_key"].split(":", 1)[0]
        source_ws = source.get("remote_workspace") or f"/root/spatialforge-rebuild/jobs/{source_id}"
        rel_mesh = ("mvs/mesh.glb"
                    if source_kind in ("mvs-v1", "pixal-v1", "pixal-mv-v1", "pixal-auto-v1")
                    else "output/0/mesh.glb")
        input_path = f"{source_ws}/{rel_mesh}"
        probe = remote.command(
            f"test -f {shlex.quote(input_path)} && echo yes || echo no", timeout=30)
        if "yes" not in probe:
            local_mesh = ROOT / "outputs" / source_id / "mesh.glb"
            if not local_mesh.is_file():
                raise FileNotFoundError("Source model file is no longer available")
            remote.upload(local_mesh, f"{workspace}/input.glb")
            input_path = f"{workspace}/input.glb"
        worker_dir = Path(__file__).resolve().parents[1] / "worker"
        for local_name, remote_name in (("rig_job.py", "rig_job.py"),
                                        ("rig_animate.py", "rig_animate.py")):
            script = worker_dir / local_name
            if not script.is_file():
                raise FileNotFoundError(f"Required rig worker file is missing: {script}")
            remote.upload(script, f"{workspace}/{remote_name}")
        command = (
            f"flock -w 3600 /root/spatialforge-rebuild/gpu.lock "
            f"/opt/wm-data/mamba/envs/unirig/bin/python {workspace}/rig_job.py "
            f"--input {shlex.quote(input_path)} --workspace {workspace} "
            f"--unirig /opt/wm-data/UniRig --animate {workspace}/rig_animate.py "
            f"--log {workspace}/inference.log"
        )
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


def reconcile(remote):
    """Recover jobs left in "running" by a runner restart.

    Reattach to live remote computations and finish completed ones instead of
    failing work whose GPU process is still healthy. Only truly dead orphans
    are failed, and their unused credit is returned.
    """
    with store.connect() as conn:
        rows = conn.execute("SELECT * FROM jobs WHERE status='running'").fetchall()
    for raw_row in rows:
        row = dict(raw_row)
        workspace = row["remote_workspace"] or f"/root/spatialforge-rebuild/jobs/{row['id']}"
        try:
            state = snapshot(remote, workspace)
        except Exception:
            continue
        if state.get("result"):
            try:
                store.finish(row["id"], result=collect(row, remote, workspace))
            except Exception as exc:
                store.finish(row["id"], error=str(exc))
                refund_if_unbuilt(row)
            continue
        if state.get("alive"):
            def watch(job_row=row, ws=workspace):
                try:
                    store.finish(job_row["id"], result=monitor(job_row, remote, ws))
                except Exception as exc:
                    try:
                        store.finish(job_row["id"], error=str(exc))
                    finally:
                        refund_if_unbuilt(job_row)
            threading.Thread(target=watch, daemon=True).start()
            print(f"reattached live job {row['id']}", flush=True)
            continue
        try:
            store.finish(row["id"], error="任务在 runner 重启时中断，请重新提交")
            refund_if_unbuilt(row)
            print(f"reconciled orphaned job {row['id']}", flush=True)
        except Exception:
            pass


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--once", action="store_true")
    parser.add_argument("--resume", help="Observe an existing remote job without uploading or restarting it")
    args = parser.parse_args()
    remote = Remote()
    reconcile(remote)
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
            refund_if_unbuilt(job)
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
                refund_if_unbuilt(job)
        if args.once:
            return
        time.sleep(2)


if __name__ == "__main__":
    main()
