"""Independent queue consumer: python -m app.runner [--once]."""

import argparse
import json
import os
import shlex
import subprocess
import sys
import threading
import time
from pathlib import Path
from zipfile import ZipFile
import contextlib

from app.main import ROOT, store
from app.remote import Remote, RemoteError


def seva_orbit_degrees():
    """Total orbit arc for single-reference SEVA runs (default: 40-degree baseline)."""
    raw = os.environ.get("SF_SEVA_ORBIT_DEGREES", "40")
    try:
        degrees = float(raw)
    except ValueError as exc:
        raise ValueError(f"SF_SEVA_ORBIT_DEGREES must be a number, got {raw!r}") from exc
    if not 0 < degrees <= 360:
        raise ValueError(f"SF_SEVA_ORBIT_DEGREES must be in (0, 360], got {degrees:g}")
    return degrees


def seva_save_diagnostics():
    """Keep first/second sampling passes on the host for comparison runs."""
    return os.environ.get("SF_SEVA_SAVE_DIAGNOSTICS", "0") == "1"


def heartbeat_file():
    return ROOT / f"runner-{os.getpid()}.heartbeat.json"


def heartbeat_loop(stop, state):
    path = heartbeat_file()
    tmp = path.with_suffix(".tmp")
    while not stop.is_set():
        payload = {
            **state,
            "seva": bool(state.get("seva", False)),
            "pid": os.getpid(),
            "host": os.environ.get("SF_REMOTE_HOST", "ip.fz8.suanlix.cn"),
            "port": int(os.environ.get("SF_REMOTE_PORT", "17348")),
            "heartbeat_at": time.time(),
        }
        try:
            tmp.write_text(json.dumps(payload), encoding="utf-8")
            os.replace(tmp, path)
        except OSError:
            pass
        stop.wait(5)
    try:
        path.unlink(missing_ok=True)
    except OSError:
        pass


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
  raw=b' '.join(args)
  if str(w).encode() not in raw: continue
  for script in ('pipeline.sh','mvs_pipeline.sh','infer.py','run_seva.py','bash -c'):
   suffix=('/'+script).encode()
   if script.encode() in raw or any(a==script.encode() or a.endswith(suffix) for a in args):
    out['alive']=True
 except (OSError,PermissionError): pass
try:
 log_text=(w/'inference.log').read_text(errors='replace')
 lines=log_text.splitlines()
 out['logTail']='\\n'.join(lines[-400:])
except OSError: pass
print(json.dumps(out))
""" % workspace
    state = json.loads(remote.command("python3 -c " + shlex.quote(script)))
    log_tail = state.pop("logTail", None)
    state["logTail"] = log_tail
    return state


def mirror_log(job_id, log_tail):
    """Keep the newest remote log chunk on disk so the UI always has a log to page."""
    if not log_tail:
        return
    path = ROOT / "outputs" / job_id / "inference.log"
    tmp = path.with_suffix(".tmp")
    try:
        path.parent.mkdir(parents=True, exist_ok=True)
        tmp.write_text(log_tail, encoding="utf-8", errors="replace")
        os.replace(tmp, path)
    except OSError:
        pass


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
    kind = job["request_key"].split(":", 1)[0]
    if kind == "seva-mvs-v1" and remote.command(
        f"test -f {shlex.quote(workspace + '/seva/frames-ready')} && echo ready || echo missing"
    ).strip().endswith("ready"):
        publish_seva_run(job, remote, workspace, manifest if manifest.get("status") == "completed" else None)
    if manifest.get("status") != "completed":
        log_text = ""
        log_path = output / "inference.log"
        if log_path.is_file():
            log_text = log_path.read_text(encoding="utf-8", errors="replace")
        if "No space left on device" in log_text:
            raise RuntimeError("GPU 主机磁盘写满，重建中断（稠密深度图是最大产物）。")
        raise RuntimeError(f"Remote computation failed: {manifest}")
    if kind == "seva-views-v1":
        publish_seva_run(job, remote, workspace)
        return manifest
    mesh = "mvs/mesh.glb" if kind in {"mvs-v1", "seva-mvs-v1"} else "output/0/mesh.glb"
    local_mesh = output / "mesh.glb"
    remote.download(f"{workspace}/{mesh}", local_mesh)
    inspect_script = Path(__file__).resolve().parents[1] / "worker/inspect_asset.py"
    checked = subprocess.run(
        [sys.executable, str(inspect_script), str(local_mesh), str(output / "quality-report.json")],
        capture_output=True, text=True, timeout=300,
    )
    if checked.returncode:
        raise RuntimeError(f"Local GLB audit failed: {checked.stderr[-1000:]}")
    manifest["geometryReport"] = json.loads((output / "quality-report.json").read_text())
    (output / "manifest.json").write_text(json.dumps(manifest, indent=2), encoding="utf-8")
    if "invalid_geometry" in manifest["geometryReport"].get("issues", []):
        raise RuntimeError(f"Exported GLB has invalid geometry: {manifest['geometryReport']['issues']}")
    if kind == "seva-mvs-v1":
        publish_seva_run(job, remote, workspace, manifest)
    return manifest


def publish_seva_run(job, remote, workspace, manifest=None):
    """Pull a completed SEVA frame set into the gallery's flat data layout."""
    run_id = job["id"]
    remote_dir = f"{workspace}/seva"
    run_dir = ROOT / "seva-views" / run_id
    run_dir.mkdir(parents=True, exist_ok=True)
    remote.download(f"{remote_dir}/anchor.png", run_dir / "anchor.png")
    # Both job kinds publish the same 24-frame single arc.
    for index in range(24):
        remote.download(f"{remote_dir}/frame-{index:03d}.png", run_dir / f"frame-{index:03d}.png")
    # Publish the completion marker only after every frame is available.
    remote.download(f"{remote_dir}/run.json", run_dir / "run.json")
    # Sampling-pass diagnostics, fetched once per run after the final frames.
    for folder, prefix in (("first-pass", "first-pass"), ("second-pass", "second-pass")):
        src_root = f"/opt/wm/seva/runs/{run_id}/out/img2trajvid_s-prob/scene/{folder}"
        listing = remote.command(
            f"find {shlex.quote(src_root)} -type f -path '*/samples-rgb/*.png' -printf '%P\\n' 2>/dev/null | sort"
        )
        for relative in filter(None, listing.splitlines()):
            safe = Path(relative)
            if safe.is_absolute() or ".." in safe.parts or safe.suffix.lower() != ".png":
                continue
            destination = run_dir / folder / safe
            destination.parent.mkdir(parents=True, exist_ok=True)
            remote.download(f"{src_root}/{relative}", destination)
    if manifest is None:
        return
    (run_dir / "sfm-report.json").write_text(
        json.dumps(manifest.get("sfm") or {}, indent=2), encoding="utf-8"
    )
    geometry = manifest.get("geometryReport")
    if geometry:
        (run_dir / "geometry-report.json").write_text(json.dumps(geometry, indent=2), encoding="utf-8")
    local_mesh = ROOT / "outputs" / run_id / "mesh.glb"
    if local_mesh.is_file():
        import shutil
        shutil.copyfile(local_mesh, run_dir / "mesh.glb")


def monitor(job, remote, workspace):
    failures = 0
    seva_published = False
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
        log_tail = state.pop("logTail", None)
        kind = job["request_key"].split(":", 1)[0]
        if kind in {"seva-mvs-v1", "seva-views-v1"} and not seva_published and remote.command(
            f"test -f {shlex.quote(workspace + '/seva/frames-ready')} && echo ready || echo missing"
        ).strip().endswith("ready"):
            publish_seva_run(job, remote, workspace)
            seva_published = True
        if kind in {"seva-mvs-v1", "seva-views-v1"} and state.get("result") and not seva_published:
            with contextlib.suppress(Exception):
                publish_seva_run(job, remote, workspace)
            seva_published = True
        if state.get("result"):
            result = collect(job, remote, workspace)
            return result
        if not state["alive"]:
            if log_tail:
                mirror_log(job["id"], log_tail)
            raise RuntimeError("Remote process stopped without result.json; inspect inference.log")
        mirror_log(job["id"], log_tail)
        progress = state.get("progress", {"stage": "waiting_gpu"})
        if log_tail:
            # Store only a short tail in SQLite; the full chunk lives on disk.
            progress = {**progress, "logTail": "\n".join(log_tail.splitlines()[-40:])}
        store.progress(job["id"], progress)
        time.sleep(10)


def render_budget(local_source, *, seva=False):
    """Choose image/depth caps; SEVA uses a calibrated high-detail preset."""
    try:
        with ZipFile(local_source) as bundle:
            count = sum(
                1 for name in bundle.namelist()
                if name.lower().endswith((".jpg", ".jpeg", ".png", ".tif", ".tiff"))
            )
    except Exception:
        return []
    if seva:
        return [
            "SF_PROFILE=quality", "SF_COLMAP=/opt/colmap-cuda/bin/colmap", "SF_COLMAP_GPU=1",
            "SF_PYTHON=/usr/bin/python3", "SF_MVS_DIR=/opt/mvs-cuda/build/bin",
            "OMP_NUM_THREADS=8", "MKL_NUM_THREADS=8", "OPENBLAS_NUM_THREADS=8",
            "SF_SINGLE_CAMERA=1", "SF_SIFT_MAX_SIZE=2048",
            "SF_UNDISTORT_MAX_SIZE=704", "SF_DENSIFY_MAX_RESOLUTION=704",
            "SF_DENSIFY_RESOLUTION_LEVEL=0", "SF_SINGLE_COMPONENT=1",
        ]
    if count > 80:
        limit, level = "1536", "1"
    else:
        limit, level = "2048", "1"
    return [f"SF_UNDISTORT_MAX_SIZE={limit}", f"SF_DENSIFY_MAX_RESOLUTION={limit}",
            f"SF_DENSIFY_RESOLUTION_LEVEL={level}"]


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
        copied = False
        if parent_workspace:
            copied = remote.command(
                f"test -f {shlex.quote(parent_workspace + '/source.zip')} && "
                f"cp {shlex.quote(parent_workspace + '/source.zip')} {shlex.quote(workspace + '/source.zip')} "
                "&& echo copied || echo missing"
            ).strip().endswith("copied")
        if not copied:
            if local_source.is_file():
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
        command = (
            " ".join(render_budget(local_source))
            + f" flock -w 3600 /root/spatialforge-rebuild/gpu.lock {workspace}/pipeline.sh {workspace}"
        )
    elif kind in {"seva-mvs-v1", "seva-views-v1"}:
        if (remote.host, remote.port) != ("ip.fz8.suanlix.cn", 17348):
            raise RuntimeError("24-view generation requires GPU host A")
        local_source = ROOT / "inputs" / f"{digest}.png"
        if local_source.is_file():
            remote.upload(local_source, f"{workspace}/input.png")
        elif parent_workspace:
            remote.command(
                f"cp {shlex.quote(parent_workspace + '/input.png')} "
                f"{shlex.quote(workspace + '/input.png')}"
            )
        else:
            raise FileNotFoundError("Original SEVA image input is no longer available")
        worker_dir = Path(__file__).resolve().parents[1] / "worker"
        seva_script = Path(__file__).resolve().parents[1] / "tools" / "seva" / "run_a.py"
        remote.upload(seva_script, f"{workspace}/run_seva.py")
        for local_name, remote_name in (
            ("mvs_pipeline.sh", "pipeline.sh"),
            ("embed_texture.py", "embed_texture.py"),
            ("filter_glb_components.py", "filter_glb_components.py"),
            ("orient_glb.py", "orient_glb.py"),
            ("inspect_asset.py", "inspect_asset.py"),
        ):
            remote.upload(worker_dir / local_name, f"{workspace}/{remote_name}")
        remote.command(f"chmod +x {workspace}/pipeline.sh")
        # Host A baseline: one 40-degree arc, 24 frames at 576px. Keep the
        # original photo as the only anchor; chained hops amplify tail defects.
        # Operators can widen the arc or keep sampling diagnostics for comparison
        # runs via env vars; defaults reproduce the baseline exactly.
        orbit_degrees, l_short, window, frame_count = seva_orbit_degrees(), 576, 10, 24
        orbit_tag = f"{orbit_degrees:g}"
        diagnostic_flag = " --save_pass_diagnostics" if seva_save_diagnostics() else ""
        commands = f'''#!/bin/bash
set -euo pipefail
WS={shlex.quote(workspace)}
RUN_NAME={shlex.quote(job_id)}
cd /root/spatialforge-rebuild
exec > >(tee -a "$WS/inference.log") 2>&1
trap 'code=$?; if [ "$code" -ne 0 ] && [ ! -s "$WS/result.json" ]; then stage=seva; printf '\\''{{"status":"failed","stage":"%s","exitCode":%s}}\\n'\\'' "$stage" "$code" > "$WS/result.json"; fi' EXIT
mkdir -p "$WS/seva"
printf '{{"stage":"seva","status":"running","startedAt":%s}}\\n' "$(date +%s)" > "$WS/progress.json"
/opt/wm/venv/bin/python "$WS/run_seva.py" --image "$WS/input.png" --name "$RUN_NAME" --num_targets {frame_count - 1} --orbit_degrees {orbit_degrees:g} --orbit_direction cw --L_short {l_short} --window {window} --cfg 4.0,2.0 --camera_scale 2.0 --seed 23 --chunk_strategy interp-gt{diagnostic_flag} 2>&1 | tee "$WS/seva.log"
/usr/bin/python3 - "$RUN_NAME" "$WS" {frame_count} {l_short} <<'PY'
import hashlib,json,shutil,struct,sys,zipfile
from pathlib import Path
run,ws,count,short=sys.argv[1],Path(sys.argv[2]),int(sys.argv[3]),int(sys.argv[4])
source=Path("/opt/wm/seva/runs")/run
frames=sorted((source/"out/img2trajvid_s-prob/scene/samples-rgb").glob("*.png"))
metadata=json.loads((source/"run.json").read_text())
data=[p.read_bytes() for p in frames]
if len(data)!=count: raise SystemExit(f"expected {{count}} frames, found {{len(data)}}")
if len({{hashlib.sha256(d).hexdigest() for d in data}})!=count: raise SystemExit("duplicate generated frames")
for d in data:
 if d[:8]!=bytes.fromhex("89504e470d0a1a0a") or min(struct.unpack(">II",d[16:24]))!=short: raise SystemExit(f"expected valid PNG frames with short side {{short}}")
out=ws/"seva"
for index,d in enumerate(data): (out/f"frame-{{index:03d}}.png").write_bytes(d)
with zipfile.ZipFile(ws/"source.zip","w",zipfile.ZIP_DEFLATED) as bundle:
 for d in data: bundle.writestr(hashlib.sha256(d).hexdigest()+".png",d)
metadata.update(profile="single-{orbit_tag}-{l_short}-w{window}-v1",frame_count=count,
                inputVersion="seva-reference-v2",qualityStatus="needs_review",
                coverage={{"conditionedOrbitDegrees":{orbit_degrees:g},"measured":False,"completeObject":False}})
(out/"run.json").write_text(json.dumps(metadata,indent=2))
shutil.copyfile(ws/"input.png",out/"anchor.png")
print(f"validated, merged and archived {{len(data)}} distinct frames at short side {{short}}")
PY
touch "$WS/seva/frames-ready"
printf '{{"stage":"features","status":"running","startedAt":%s}}\\n' "$(date +%s)" > "$WS/progress.json"
SF_PROFILE=quality SF_COLMAP=/opt/colmap-cuda/bin/colmap SF_COLMAP_GPU=1 SF_PYTHON=/usr/bin/python3 SF_MVS_DIR=/opt/mvs-cuda/build/bin OMP_NUM_THREADS=8 MKL_NUM_THREADS=8 OPENBLAS_NUM_THREADS=8 SF_SINGLE_CAMERA=1 SF_SIFT_MAX_SIZE=2048 SF_UNDISTORT_MAX_SIZE=2048 SF_DENSIFY_MAX_RESOLUTION=1024 SF_DENSIFY_RESOLUTION_LEVEL=0 SF_SINGLE_COMPONENT=0 SF_PRESERVE_COMPONENTS=1 "$WS/pipeline.sh" "$WS"
'''
        if kind == "seva-views-v1":
            commands = commands[:commands.index("printf '{\"stage\":\"features\"")]
            commands += f"printf '%s\\n' '{{\"status\":\"completed\",\"frameCount\":{frame_count},\"provider\":\"server-a\"}}' > \"$WS/result.json\"\n"
        command = (
            " ".join(render_budget(local_source, seva=True))
            + f" flock -w 7200 /root/spatialforge-rebuild/gpu.lock bash -c {shlex.quote(commands)}"
        )
    elif kind == "triposr-v1":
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
    else:
        raise ValueError(f"Unsupported remote job kind: {kind}")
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
    parser.add_argument("--seva-name", help="Run id to generate as one SEVA-to-MVS job")
    args = parser.parse_args()
    remote = Remote()
    if args.seva_name:
        job = store.get(args.seva_name)
        if not job or not job["request_key"].startswith("seva-mvs-v1:"):
            raise ValueError("Job is not a SEVA-to-MVS task")
        workspace = job.get("remote_workspace") or f"/root/spatialforge-rebuild/jobs/{job['id']}"
        store.set_remote_workspace(job["id"], workspace)
        remote.command(f"mkdir -p {shlex.quote(workspace)}")
        try:
            store.finish(job["id"], result=execute(job, remote))
        except Exception as exc:
            store.finish(job["id"], error=str(exc))
            raise
        return
    if args.resume:
        job = store.get(args.resume)
        if not job or job["status"] not in ("running", "failed"):
            raise ValueError("Only an existing running/failed job can be resumed")
        workspace = job.get("remote_workspace") or f"/root/spatialforge-rebuild/jobs/{job['id']}"
        store.set_remote_workspace(job["id"], workspace)
        state = snapshot(remote, workspace)
        if state.get("result"):
            if job["request_key"].startswith("seva-mvs-v1:"):
                with contextlib.suppress(Exception):
                    publish_seva_run(job, remote, workspace)
            store.resume(job["id"])
            store.finish(job["id"], result=collect(job, remote, workspace))
            return
        if not state.get("alive"):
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
    # Do not claim a user job until the configured GPU server (A) completes an
    # authenticated SSH round trip. This prevents accepted tasks from becoming
    # stuck in "running" when the host is reachable only at TCP level.
    state = {"status": "connecting", "active_job_id": None, "last_error": None, "seva": False}
    stop = threading.Event()
    heartbeat = threading.Thread(target=heartbeat_loop, args=(stop, state), daemon=True)
    heartbeat.start()
    next_remote_check = 0
    try:
        while True:
            if time.monotonic() >= next_remote_check:
                try:
                    remote.check_available()
                    state.update(status="idle", last_error=None,
                                 seva=bool(getattr(remote, "capabilities", {}).get("seva", False)),
                                 mvs=bool(getattr(remote, "capabilities", {}).get("mvs", False)))
                except RemoteError as exc:
                    state.update(status="remote_unavailable", last_error=str(exc)[:300])
                    next_remote_check = time.monotonic() + 10
                    if args.once:
                        raise
                    time.sleep(5)
                    continue
                next_remote_check = time.monotonic() + 15

            job = store.claim()
            if job:
                state.update(status="running", active_job_id=job["id"], last_error=None)
                try:
                    store.finish(job["id"], result=execute(job, remote))
                except Exception as exc:
                    # A transport failure is surfaced on the job instead of
                    # leaving it forever in "running".
                    store.finish(job["id"], error=str(exc))
                    state["last_error"] = str(exc)[:300]
                finally:
                    state.update(status="idle", active_job_id=None)
            if args.once:
                return
            time.sleep(2)
    finally:
        stop.set()
        heartbeat.join(timeout=2)


if __name__ == "__main__":
    main()
