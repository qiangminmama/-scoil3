"""Write a COLMAP text model (cameras.txt / images.txt) from the known orbit poses.

OpenMVS can densify from poses alone, so we skip SfM entirely: the camera
geometry comes from the pose conditioning that generated the views.
"""
import argparse
import json
import math
from pathlib import Path

import numpy as np


def rot_to_quat(R):
    """Rotation matrix -> (qw, qx, qy, qz)."""
    t = np.trace(R)
    if t > 0:
        s = math.sqrt(t + 1.0) * 2
        qw = 0.25 * s
        qx = (R[2, 1] - R[1, 2]) / s
        qy = (R[0, 2] - R[2, 0]) / s
        qz = (R[1, 0] - R[0, 1]) / s
    elif R[0, 0] > R[1, 1] and R[0, 0] > R[2, 2]:
        s = math.sqrt(1.0 + R[0, 0] - R[1, 1] - R[2, 2]) * 2
        qw = (R[2, 1] - R[1, 2]) / s
        qx = 0.25 * s
        qy = (R[0, 1] + R[1, 0]) / s
        qz = (R[0, 2] + R[2, 0]) / s
    elif R[1, 1] > R[2, 2]:
        s = math.sqrt(1.0 + R[1, 1] - R[0, 0] - R[2, 2]) * 2
        qw = (R[0, 2] - R[2, 0]) / s
        qx = (R[0, 1] + R[1, 0]) / s
        qy = 0.25 * s
        qz = (R[1, 2] + R[2, 1]) / s
    else:
        s = math.sqrt(1.0 + R[2, 2] - R[0, 0] - R[1, 1]) * 2
        qw = (R[1, 0] - R[0, 1]) / s
        qx = (R[0, 2] + R[2, 0]) / s
        qy = (R[1, 2] + R[2, 1]) / s
        qz = 0.25 * s
    q = np.array([qw, qx, qy, qz])
    return q / np.linalg.norm(q)


def look_at(eye, target, up=np.array([0.0, 1.0, 0.0])):
    """COLMAP convention: camera looks down +Z, +Y down."""
    fwd = target - eye
    fwd /= np.linalg.norm(fwd)
    right = np.cross(fwd, up)
    if np.linalg.norm(right) < 1e-8:
        right = np.cross(fwd, np.array([1.0, 0.0, 0.0]))
    right /= np.linalg.norm(right)
    down = np.cross(fwd, right)
    R = np.stack([right, down, fwd], axis=0)      # world -> camera
    return R


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--views", required=True, help="dir with rings.json and PNGs")
    ap.add_argument("--out", required=True, help="output COLMAP model dir")
    ap.add_argument("--radius", type=float, default=2.4)
    ap.add_argument("--fov", type=float, default=30.0)
    ap.add_argument("--expected-views", type=int, help="require the complete requested orbit set")
    args = ap.parse_args()

    src = Path(args.views)
    meta = json.loads((src / "rings.json").read_text(encoding="utf-8"))
    from PIL import Image
    entries = []
    names = set()
    dimensions = None
    for ring in meta["rings"]:
        elev = math.radians(ring["elevationDeg"])
        if not math.isfinite(elev) or len(ring["files"]) != len(ring["azimuthsDeg"]):
            raise ValueError("Incomplete orbit pose metadata")
        for name, az_deg in zip(ring["files"], ring["azimuthsDeg"]):
            if name in names or Path(name).name != name or not math.isfinite(az_deg):
                raise ValueError(f"Duplicate or invalid orbit record: {name}")
            with Image.open(src / name) as image:
                image.load()
                if dimensions is not None and dimensions != image.size:
                    raise ValueError(f"Inconsistent frame dimensions: {name}")
                dimensions = image.size
            names.add(name)
            entries.append((name, math.radians(az_deg), elev))
    if not entries or not 0 < args.fov < 180 or not math.isfinite(args.radius) or args.radius <= 0:
        raise ValueError("Invalid orbit size, FOV or radius")
    if args.expected_views is not None and len(entries) != args.expected_views:
        raise ValueError(f"Expected {args.expected_views} views, received {len(entries)}")
    entries.sort(key=lambda e: e[0])
    W, H = dimensions
    f = 0.5 * W / math.tan(math.radians(args.fov) / 2)

    out = Path(args.out)
    (out / "sparse" / "0").mkdir(parents=True, exist_ok=True)
    model = out / "sparse" / "0"

    (model / "cameras.txt").write_text(
        f"1 PINHOLE {W} {H} {f:.6f} {f:.6f} {W/2:.3f} {H/2:.3f}\n", encoding="utf-8")

    lines = []
    for i, (name, az, elev) in enumerate(entries, start=1):
        # SV3D elevation is measured from the equator (0 = level orbit), so the
        # polar angle from +Y is (90 - elevation).  The previous version fed the
        # elevation in directly as the polar angle, which put every ring near the
        # zenith and made the OpenMVS cameras disagree with the images.
        polar = math.radians(90.0) - elev
        eye = args.radius * np.array([math.sin(polar) * math.cos(az),
                                      math.cos(polar),
                                      math.sin(polar) * math.sin(az)])
        R = look_at(eye, np.zeros(3))
        q = rot_to_quat(R)
        t = -R @ eye
        lines.append(f"{i} {q[0]:.9f} {q[1]:.9f} {q[2]:.9f} {q[3]:.9f} "
                     f"{t[0]:.9f} {t[1]:.9f} {t[2]:.9f} 1 {name}")
        lines.append("")           # no 2D observations
    (model / "images.txt").write_text("\n".join(lines) + "\n", encoding="utf-8")
    (model / "points3D.txt").write_text("", encoding="utf-8")

    print(json.dumps({"images": len(entries), "w": W, "h": H, "focal": round(f, 3),
                      "model": str(model)}))
    print("POSES_TO_COLMAP_DONE")


if __name__ == "__main__":
    main()
