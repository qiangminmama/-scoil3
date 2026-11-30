"""Analyse the radial structure of a cleaned 3DGS PLY around the DUSt3R camera ring.

Prints how splats are distributed by distance from the orbit centre, so a
background shell can be cropped away without touching the object.

  python tools/splat_radial_stats.py --ply <ply> --recon <recon> --clean-json <clean.json>
"""
import argparse
import json
from pathlib import Path

import numpy as np


def read_xyz_and_color(path):
    raw = Path(path).read_bytes()
    end = raw.find(b"end_header\n") + len(b"end_header\n")
    header = raw[:end].decode("ascii")
    n = int(header.split("element vertex ")[1].split()[0])
    props = [line.split()[-1] for line in header.splitlines() if line.startswith("property ")]
    stride = 4 * len(props)
    arr = np.frombuffer(raw[end:end + n * stride], dtype=np.uint8).reshape(n, stride)
    f = arr.view("<f4")
    names = {p: i for i, p in enumerate(props)}
    xyz = f[:, [names["x"], names["y"], names["z"]]].astype(np.float64)
    sh0 = f[:, [names["f_dc_0"], names["f_dc_1"], names["f_dc_2"]]].astype(np.float64)
    rgb = np.clip(sh0 * 0.28209479177387814 + 0.5, 0, 1)
    return xyz, rgb


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--ply", required=True)
    ap.add_argument("--recon", required=True)
    ap.add_argument("--clean-json", required=True)
    ap.add_argument("--extent", type=float, default=0.0, help="override cleaned extent")
    args = ap.parse_args()

    clean = json.loads(Path(args.clean_json).read_text(encoding="utf-8"))
    k = float(clean["scaleFactor"])
    extent = args.extent or float(clean["extentAfter"])

    xyz, rgb = read_xyz_and_color(args.ply)
    # the cleaned frame has its own centre; recover the orbit centre from cameras
    cams = np.load(f"{args.recon}/cameras.npz", allow_pickle=True)
    t = cams["poses"][:, :3, 3].astype(np.float64)
    ring = t.mean(axis=0)
    radius_cam = np.linalg.norm(t - ring, axis=1).mean()
    # clean_splat centred on the median of the raw points, unknown here, so
    # estimate it from the camera ring vs the splat centroid
    # (the ring centre in the cleaned frame is what matters; recover it by
    #  matching the cloud centroid offset is not possible, so report both raw
    #  camera radius and cloud radius and let the caller crop around the median)
    centre = np.median(xyz, axis=0)
    dist = np.linalg.norm(xyz - centre, axis=1)
    qs = [50, 60, 70, 80, 90, 95, 98, 99, 100]
    print(json.dumps({
        "splats": len(xyz),
        "cameraRingRadiusRaw": round(float(radius_cam), 4),
        "extent": extent,
        "cloudCentre": centre.round(4).tolist(),
        "radiusPercentiles": {str(q): round(float(np.percentile(dist, q)), 4) for q in qs},
        "cameraRadiusClean": round(float(radius_cam * k), 4),
        "cameraDistanceOverRadius": round(float(radius_cam * k / max(np.percentile(dist, 98), 1e-9)), 3),
    }))
    print("RADIAL_DONE")


if __name__ == "__main__":
    main()
