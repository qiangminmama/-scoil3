"""Auto-rig + preset animations on the GPU host (runs with the UniRig venv).

    python rig_job.py --input mesh.glb --workspace <job workspace> \
        --unirig /opt/wm-data/UniRig --animate rig_animate.py --log inference.log

Pipeline: UniRig skeleton prediction -> skinning weights -> merge into the
textured GLB -> procedural preset animations -> <workspace>/rigged.glb.
Progress stages: skeleton/skinning/merging/animating/completed.
"""

from __future__ import annotations

import argparse
import json
import os
import pathlib
import shutil
import struct
import subprocess
import sys
import time


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser()
    parser.add_argument("--input", required=True)
    parser.add_argument("--workspace", required=True)
    parser.add_argument("--unirig", default="/opt/wm-data/UniRig")
    parser.add_argument("--animate", default="rig_animate.py")
    parser.add_argument("--log", default=None)
    return parser.parse_args()


def read_glb_json(path: pathlib.Path) -> dict:
    data = path.read_bytes()
    if data[:4] != b"glTF":
        raise ValueError("output is not a GLB file")
    clen, ctype = struct.unpack("<II", data[12:20])
    if ctype != 0x4E4F534A:
        raise ValueError("unexpected first GLB chunk")
    return json.loads(data[20:20 + clen].decode("utf-8"))


def main() -> int:
    args = parse_args()
    workspace = pathlib.Path(args.workspace)
    unirig = pathlib.Path(args.unirig)
    log_path = pathlib.Path(args.log) if args.log else workspace / "inference.log"
    started = time.time()

    def log(message: str) -> None:
        with log_path.open("a", encoding="utf-8") as fh:
            fh.write(f"{time.strftime('%H:%M:%S')} {message}\n")

    def report(stage: str, **extra) -> None:
        payload = {"stage": stage, "startedAt": started,
                   "elapsedSeconds": int(time.time() - started)}
        payload.update(extra)
        (workspace / "progress.json").write_text(json.dumps(payload), encoding="utf-8")

    def finish(result: dict) -> int:
        (workspace / "result.json").write_text(json.dumps(result, ensure_ascii=False), encoding="utf-8")
        return 0

    try:
        source = pathlib.Path(args.input)
        if not source.is_file():
            raise FileNotFoundError(f"input mesh missing: {source}")
        work_rel = f"work/{workspace.name}"
        work_dir = unirig / work_rel
        work_dir.mkdir(parents=True, exist_ok=True)
        shutil.copy2(source, work_dir / "input.glb")

        py_bin = str(pathlib.Path(sys.executable).parent)
        env = os.environ.copy()
        env["PATH"] = py_bin + os.pathsep + env.get("PATH", "")
        env.setdefault("HF_ENDPOINT", "https://hf-mirror.com")
        env.setdefault("HF_HOME", "/opt/wm-data/unirig/hf")
        env.setdefault("PYOPENGL_PLATFORM", "egl")

        def run(cmd: list[str], stage: str, timeout: int = 2400,
                output: pathlib.Path | None = None) -> None:
            log(f"== {stage}: {' '.join(cmd[:3])}")
            with log_path.open("a", encoding="utf-8") as fh:
                proc = subprocess.run(cmd, cwd=str(unirig), env=env,
                                      stdout=fh, stderr=subprocess.STDOUT, timeout=timeout)
            if proc.returncode != 0:
                # bpy can crash during interpreter teardown after a successful
                # export; accept the result when the expected file is complete.
                if output is not None and output.is_file() and output.stat().st_size > 1024:
                    log(f"== {stage} exited with code {proc.returncode} but output exists")
                else:
                    raise RuntimeError(f"{stage} exited with code {proc.returncode}")
            log(f"== {stage} finished")

        # Clean stale extraction data for this job so nothing leaks between runs.
        shutil.rmtree(unirig / "tmp" / work_rel, ignore_errors=True)

        report("skeleton")
        run(["bash", "launch/inference/generate_skeleton.sh",
             "--input", f"{work_rel}/input.glb",
             "--output", f"{work_rel}/skeleton.fbx",
             "--force_override", "true"], "skeleton")
        if not (work_dir / "skeleton.fbx").is_file():
            raise RuntimeError("skeleton.fbx was not produced")

        report("skinning")
        run(["bash", "launch/inference/generate_skin.sh",
             "--input", f"{work_rel}/skeleton.fbx",
             "--output", f"{work_rel}/skin.fbx",
             "--force_override", "true"], "skinning")
        if not (work_dir / "skin.fbx").is_file():
            raise RuntimeError("skin.fbx was not produced (check inference.log)")

        report("merging")
        run(["bash", "launch/inference/merge.sh",
             "--source", f"{work_rel}/skin.fbx",
             "--target", f"{work_rel}/input.glb",
             "--output", f"{work_rel}/rigged_static.glb"], "merging")
        if not (work_dir / "rigged_static.glb").is_file():
            raise RuntimeError("rigged_static.glb was not produced")

        report("animating")
        animate_script = pathlib.Path(args.animate)
        if not animate_script.is_file():
            animate_script = unirig / "rig_animate.py"
        run([sys.executable, str(animate_script),
             "--input", f"{work_rel}/rigged_static.glb",
             "--output", f"{work_rel}/rigged.glb"], "animating",
            output=work_dir / "rigged.glb")
        if not (work_dir / "rigged.glb").is_file():
            raise RuntimeError("animated rigged.glb was not produced")

        final = workspace / "rigged.glb"
        shutil.copy2(work_dir / "rigged.glb", final)
        gltf = read_glb_json(final)
        animations = [a.get("name") for a in gltf.get("animations", [])]
        bones = sum(len(s.get("joints", [])) for s in gltf.get("skins", []))
        result = {
            "status": "completed",
            "rigged": "rigged.glb",
            "animations": animations,
            "bones": bones,
            "bytes": final.stat().st_size,
            "seconds": round(time.time() - started, 1),
        }
        report("completed", animations=animations, bones=bones)
        log(f"rig done: bones={bones} animations={animations} bytes={final.stat().st_size}")
        return finish(result)
    except Exception as exc:  # noqa: BLE001 - always leave a result behind
        import traceback
        log(f"rig failed: {type(exc).__name__}: {exc}")
        with log_path.open("a", encoding="utf-8") as fh:
            traceback.print_exc(file=fh)
        return finish({"status": "failed", "error": f"{type(exc).__name__}: {exc}"[:2000]})


if __name__ == "__main__":
    raise SystemExit(main())
