"""Run COLMAP and OpenMVS on the machine serving the local queue."""

import os
import re
import shutil
import subprocess
import tempfile
import zipfile
from pathlib import Path

from tools.omvs_to_glb import pack, publish

LOCAL_KIND = "mvs-local-v1"
MVS_COMMANDS = ("InterfaceCOLMAP", "DensifyPointCloud", "ReconstructMesh", "TextureMesh")


def enabled():
    return os.getenv("SF_RECONSTRUCTION_BACKEND", "").lower() == "local"


def executables():
    suffix = ".exe" if os.name == "nt" else ""
    colmap = os.getenv("SF_COLMAP_BIN") or shutil.which("colmap")
    mvs_folder = os.getenv("SF_OPENMVS_BIN")
    mvs = {name: (str(Path(mvs_folder) / (name + suffix)) if mvs_folder else shutil.which(name))
           for name in MVS_COMMANDS}
    missing = [name for name, path in {"COLMAP": colmap, **mvs}.items() if not path or not Path(path).is_file()]
    if missing:
        raise ValueError("本地重建缺少程序：" + "、".join(missing) + "。请检查 SF_COLMAP_BIN 和 SF_OPENMVS_BIN。")
    return str(Path(colmap).resolve()), {name: str(Path(path).resolve()) for name, path in mvs.items()}


def model_views(images_file):
    with images_file.open(encoding="utf-8") as stream:
        for line in stream:
            if line.startswith("# Number of images:"):
                return int(line.split(":")[1].split(",")[0])
    return 0


def reconstruct(store, job):
    job_id = job["id"]
    digest = job["request_key"].split(":")[1]
    source = store.root / "reconstruction-inputs" / f"{digest}.zip"
    output = store.root / "outputs" / job_id
    output.mkdir(parents=True, exist_ok=True)
    colmap, mvs = executables()
    with tempfile.TemporaryDirectory(prefix="mvs-", dir=output) as tmp, (output / "reconstruction.log").open(
        "wb", buffering=0
    ) as log:
        work = Path(tmp)
        images = work / "images"
        sparse = work / "sparse"
        images.mkdir()
        sparse.mkdir()
        with zipfile.ZipFile(source) as archive:
            members = archive.namelist()
            if not 3 <= len(members) <= 150 or any(not re.fullmatch(r"[a-f0-9]{64}\.(?:png|jpg)", x) for x in members):
                raise ValueError("本地重建图像包无效。")
            archive.extractall(images, members)

        def run(stage, executable, *args):
            store.progress(job_id, {"stage": stage, "status": "running", "backend": "local"})
            command = [executable, *map(str, args)]
            log.write(("\n" + subprocess.list2cmdline(command) + "\n").encode())
            try:
                subprocess.run(command, cwd=work, stdout=log, stderr=subprocess.STDOUT, check=True,
                               timeout=1200, creationflags=getattr(subprocess, "CREATE_NO_WINDOW", 0))
            except subprocess.TimeoutExpired as exc:
                raise ValueError(f"本地重建在 {stage} 阶段超时。") from exc
            except subprocess.CalledProcessError as exc:
                if stage == "mapping" and args[0] == "mapper":
                    raise ValueError("视图未能建立共同相机解。相邻图像需要有足够的重叠，场景布局和材质也要一致。") from exc
                raise ValueError(f"本地重建在 {stage} 阶段失败（退出码 {exc.returncode}）。") from exc

        run("features", colmap, "feature_extractor", "--database_path", "database.db", "--image_path", images,
            "--ImageReader.camera_model", "SIMPLE_RADIAL", "--FeatureExtraction.use_gpu", "0",
            "--FeatureExtraction.num_threads", "8", "--SiftExtraction.max_num_features", "8192")
        run("matching", colmap, "exhaustive_matcher", "--database_path", "database.db",
            "--FeatureMatching.use_gpu", "0", "--FeatureMatching.num_threads", "8")
        run("mapping", colmap, "mapper", "--database_path", "database.db", "--image_path", images,
            "--output_path", sparse, "--Mapper.min_num_matches", "20", "--Mapper.init_min_num_inliers", "40",
            "--Mapper.init_min_tri_angle", "6", "--Mapper.num_threads", "8")
        candidates = []
        for model in sorted(sparse.iterdir()):
            if not (model / "images.bin").is_file():
                continue
            run("mapping", colmap, "model_converter", "--input_path", model, "--output_path", model,
                "--output_type", "TXT")
            candidates.append((model_views(model / "images.txt"), model))
        count, registered = max(candidates, default=(0, None))
        if count < min(4, len(members)) or count * 5 < len(members) * 4:
            raise ValueError(f"只有 {count}/{len(members)} 张图建立了共同相机解。请增加相邻视角重叠，保持布局和材质一致。")
        dense = work / "dense"
        run("undistort", colmap, "image_undistorter", "--image_path", images, "--input_path", registered,
            "--output_path", dense, "--output_type", "COLMAP")
        run("interface", mvs["InterfaceCOLMAP"], "-i", dense, "-o", "scene.mvs",
            "--image-folder", dense / "images")
        run("densify", mvs["DensifyPointCloud"], "-i", "scene.mvs", "-o", "scene_dense.mvs",
            "--resolution-level", "0", "--max-resolution", "1536", "--number-views-fuse", "2", "--max-threads", "8")
        run("reconstruct", mvs["ReconstructMesh"], "-i", "scene_dense.mvs", "-o", "scene_mesh.mvs",
            "--close-holes", "0", "--smooth", "0", "--max-threads", "8")
        run("texture", mvs["TextureMesh"], "-i", "scene_mesh.mvs", "-o", "scene_textured.mvs",
            "--export-type", "obj", "--resolution-level", "0", "--close-holes", "0",
            "--global-seam-leveling", "1", "--local-seam-leveling", "1", "--max-threads", "8")
        store.progress(job_id, {"stage": "postprocess", "status": "running", "backend": "local"})
        raw, stats = pack(work / "scene_textured.obj")
        if stats["faces"] < 1000 or not stats.get("atlases"):
            raise ValueError("本地重建没有得到足够的带纹理网格。")
        publish(output / "mesh.glb", raw)
    return {**stats, "backend": "local", "registered_views": count, "input_views": len(members)}


def run_worker(store, stop):
    while not stop.is_set():
        job = store.claim(local=True)
        if job is None:
            stop.wait(1)
            continue
        try:
            store.finish(job["id"], result=reconstruct(store, job))
        except Exception as exc:
            store.finish(job["id"], error=str(exc))
