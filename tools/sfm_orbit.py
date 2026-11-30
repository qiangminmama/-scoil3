"""Structure-from-motion on an SV3D orbit, exporting DUSt3R-compatible cameras.

COLMAP (via pycolmap) recovers accurate, drift-free poses for a 21-frame orbit
that a two-view pointmap model handles poorly. Output layout matches what
train_splat.py expects:

  <out>/cameras.npz  poses (N,4,4) camera-to-world, focals, pps, sizes, names
  <out>/points.npz   pts (N,3), cols (N,3) uint8

  python tools/sfm_orbit.py --images D:/AI/tmp/sv3d_obj --out D:/AI/tmp/sfm_obj
"""
import argparse
import json
import shutil
from pathlib import Path

import numpy as np
import pycolmap


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--images", required=True)
    ap.add_argument("--out", required=True)
    ap.add_argument("--max-features", type=int, default=12000)
    ap.add_argument("--peak", type=float, default=0.004)
    ap.add_argument("--min-matches", type=int, default=20)
    args = ap.parse_args()

    src = Path(args.images)
    out = Path(args.out)
    img_dir = out / "images"
    img_dir.mkdir(parents=True, exist_ok=True)
    names = sorted(p.name for p in src.glob("frame_*.png") if p.name[6:8].isdigit())
    if not names:
        raise SystemExit(f"no frames in {src}")
    for n in names:
        dst = img_dir / n
        if not dst.exists() or dst.stat().st_size != (src / n).stat().st_size:
            shutil.copy2(src / n, dst)
    db = out / "database.db"
    if db.exists():
        db.unlink()
    sparse = out / "sparse"
    sparse.mkdir(exist_ok=True)

    ext = pycolmap.FeatureExtractionOptions()
    ext.sift.max_num_features = args.max_features
    ext.sift.peak_threshold = args.peak
    print("extract", flush=True)
    pycolmap.extract_features(str(db), str(img_dir), camera_mode=pycolmap.CameraMode.SINGLE,
                              extraction_options=ext, device=pycolmap.Device.cpu)
    print("match", flush=True)
    pycolmap.match_exhaustive(str(db), device=pycolmap.Device.cpu)
    print("map", flush=True)
    opts = pycolmap.IncrementalPipelineOptions()
    opts.min_num_matches = args.min_matches
    recs = pycolmap.incremental_mapping(str(db), str(img_dir), str(sparse), options=opts)
    if not recs:
        raise SystemExit("SFM_FAILED no reconstruction")
    rec = max(recs.values(), key=lambda r: r.num_reg_images())
    print("reconstructions", len(recs), "best images", rec.num_reg_images(),
          "points", rec.num_points3D(), flush=True)
    (out / "rec").mkdir(exist_ok=True)
    rec.write(str(out / "rec"))

    order = [n for n in names if rec.find_image_with_name(n) is not None]
    poses, focals, pps, sizes, pts, cols = [], [], [], [], [], []
    for n in order:
        img = rec.find_image_with_name(n)
        cam = rec.camera(img.camera_id)
        poses.append(img.cam_from_world().inverse().matrix())
        focals.append(cam.focal_length)
        pps.append([cam.principal_point_x, cam.principal_point_y])
        sizes.append([cam.height, cam.width])
    for p in rec.points3D.values():
        pts.append(p.xyz)
        cols.append(p.color)
    poses = np.stack(poses).astype(np.float64)
    np.savez(out / "cameras.npz", poses=poses, focals=np.array(focals, dtype=np.float64),
             pps=np.array(pps, dtype=np.float64), sizes=np.array(sizes, dtype=np.int64),
             names=np.array(order))
    np.savez(out / "points.npz", pts=np.array(pts, dtype=np.float32),
             cols=np.array(cols, dtype=np.uint8))

    # orbit diagnostics
    c2w = poses
    centres = c2w[:, :3, 3]
    cen = centres.mean(0)
    rel = centres - cen
    # fit plane normal from centres, then radius / azimuth spacing
    _, s, vt = np.linalg.svd(rel, full_matrices=False)
    normal = vt[-1]
    tilt = float(np.degrees(np.arccos(abs(normal[1]) / max(np.linalg.norm(normal), 1e-9))))
    radii = np.linalg.norm(rel, axis=1)
    # angles in fitted plane
    basis_u = vt[0]
    basis_v = vt[1]
    ang = np.degrees(np.arctan2(rel @ basis_v, rel @ basis_u))
    ang = np.sort(np.mod(ang, 360))
    steps = np.diff(np.concatenate([ang, ang[:1] + 360]))
    errs = [img.mean_reproj_error for img in rec.images.values()]
    summary = {
        "registered": len(order), "total": len(names), "points3D": rec.num_points3D(),
        "meanReprojError": round(float(np.mean(errs)), 3),
        "camModel": str(rec.camera(rec.images[0].camera_id).model_name),
        "focal": round(float(focals[0]), 2),
        "radiusMean": round(float(radii.mean()), 4), "radiusStd": round(float(radii.std()), 4),
        "planeTiltDeg": round(tilt, 2),
        "azimuthStepDeg": [round(float(steps.min()), 1), round(float(steps.max()), 1)],
        "missing": [n for n in names if n not in order],
    }
    (out / "sfm.json").write_text(json.dumps(summary, indent=2), encoding="utf-8")
    print(json.dumps(summary, indent=2))
    print("SFM_DONE")


if __name__ == "__main__":
    main()
