"""Calibrate generated views with COLMAP before sending them to dense reconstruction."""
import argparse
import json
import math
import os
import sqlite3
import subprocess
from pathlib import Path

from PIL import Image

from colmap_to_cameras import read_images
from check_calibration import check as check_camera
from check_calibration import parse_cameras


def run(views, out, colmap, expected, gpu):
    rings = json.loads((views / "rings.json").read_text(encoding="utf-8-sig"))["rings"]
    names = sorted(name for ring in rings for name in ring["files"])
    if len(names) != expected or len(set(names)) != expected:
        raise ValueError(f"Expected {expected} distinct views, got {len(set(names))}")
    if any(Path(name).name != name or not (views / name).is_file() for name in names):
        raise ValueError("Invalid or missing frame in rings.json")
    sizes = set()
    for name in names:
        with Image.open(views / name) as image:
            image.load()
            sizes.add(image.size)
    if len(sizes) != 1:
        raise ValueError("Generated views must share one image size")
    out.mkdir()
    image_list = out / "views.txt"
    image_list.write_text("\n".join(names) + "\n", encoding="utf-8")
    db = out / "database.db"
    sparse = out / "sparse"
    sparse.mkdir()
    common = ["--database_path", str(db)]

    def colmap_run(stage, *args):
        with (out / f"{stage}.log").open("wb") as log:
            subprocess.run([colmap, stage, *args], stdout=log, stderr=subprocess.STDOUT, check=True)

    def options(stage):
        result = subprocess.run([colmap, stage, "-h"], capture_output=True, check=True)
        return result.stdout + result.stderr

    extraction_options = options("feature_extractor")
    extraction_gpu = ("--FeatureExtraction.use_gpu" if b"--FeatureExtraction.use_gpu" in extraction_options
                      else "--SiftExtraction.use_gpu")
    colmap_run("feature_extractor", *common, "--image_path", str(views),
               "--image_list_path", str(image_list), "--ImageReader.camera_model", "PINHOLE",
               "--ImageReader.single_camera", "1", extraction_gpu, gpu)
    with sqlite3.connect(db) as database:
        textured_views = database.execute(
            "SELECT COUNT(*) FROM keypoints WHERE rows >= 15"
        ).fetchone()[0]
    verified_pairs = 0
    if textured_views >= 2:
        matching_options = options("exhaustive_matcher")
        matching_gpu = ("--FeatureMatching.use_gpu" if b"--FeatureMatching.use_gpu" in matching_options
                        else "--SiftMatching.use_gpu")
        guided = []
        for option in ("--FeatureMatching.guided_matching", "--SiftMatching.guided_matching"):
            if option.encode() in matching_options:
                guided = [option, "1"]
                break
        colmap_run("exhaustive_matcher", *common, matching_gpu, gpu, *guided)
        with sqlite3.connect(db) as database:
            verified_pairs = database.execute(
                "SELECT COUNT(*) FROM two_view_geometries WHERE rows >= 15"
            ).fetchone()[0]
    if verified_pairs:
        colmap_run("mapper", *common, "--image_path", str(views), "--output_path", str(sparse),
                   "--Mapper.ba_refine_principal_point", "0")
    candidates = []
    for model in sparse.iterdir():
        if (model / "images.bin").is_file():
            with (model / "images.bin").open("rb") as stream:
                count = int.from_bytes(stream.read(8), "little")
            candidates.append((count, model))
    count, model = max(candidates, default=(0, None))
    report = {"inputViews": expected, "registeredViews": count, "components": len(candidates),
              "viewsWithFeatures": textured_views, "verifiedPairs": verified_pairs, "coverageByRing": [], "status": "insufficient_geometry"}
    if model is not None:
        model_txt = out / "model"
        model_txt.mkdir()
        colmap_run("model_converter", "--input_path", str(model), "--output_path", str(model_txt),
                   "--output_type", "TXT")
        registered = {image["name"] for image in read_images(model_txt / "images.txt")}
        for ring in rings:
            files = ring["files"]
            report["coverageByRing"].append({"elevation": ring["elevationDeg"], "total": len(files),
                                             "registered": sum(name in registered for name in files)})
        supported = all(r["total"] and r["registered"] >= math.ceil(0.75 * r["total"])
                        for r in report["coverageByRing"])
        with (model / "points3D.bin").open("rb") as stream:
            report["triangulatedPoints"] = int.from_bytes(stream.read(8), "little")
        cameras = [check_camera(c) for c in parse_cameras(model_txt / "cameras.txt")]
        report["cameras"] = cameras
        plausible_camera = all(c["ok"] is not False for c in cameras)
        if not plausible_camera:
            # A near-degenerate baseline lets COLMAP return a "model" with an
            # impossible focal length; MVS then makes a one-sided relief.
            report["status"] = "degenerate_calibration"
        elif count >= math.ceil(0.9 * expected) and supported and report["triangulatedPoints"] >= 100:
            report["status"] = "ready_for_dense"
    (out / "calibration.json").write_text(json.dumps(report, indent=2), encoding="utf-8")
    print(json.dumps(report))
    return report["status"] == "ready_for_dense"


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--views", type=Path, required=True)
    parser.add_argument("--out", type=Path, required=True)
    parser.add_argument("--expected-views", type=int, default=126)
    parser.add_argument("--colmap", default=os.environ.get("COLMAP_BIN", "colmap"))
    parser.add_argument("--gpu", choices=("0", "1"), default=os.environ.get("SF_COLMAP_GPU", "1"))
    options = parser.parse_args()
    raise SystemExit(0 if run(options.views.resolve(), options.out.resolve(), options.colmap,
                              options.expected_views, options.gpu) else 2)
