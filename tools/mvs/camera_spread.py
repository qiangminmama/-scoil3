"""Measure the camera distribution COLMAP actually recovered for a model.

Whether a frame set can reconstruct a full object is decided by where its
cameras ended up, not by how the frames look. This reads a COLMAP sparse model
(binary or text) and reports the azimuth range the cameras span around the
scene, the angular gap between neighbours, and how far each sits from the
centre.

Usage: camera_spread.py <sparse-model-dir>
"""

from __future__ import annotations

import json
import struct
import sys
from pathlib import Path

import numpy as np


def read_images_bin(path: Path) -> dict[int, tuple[np.ndarray, np.ndarray, str]]:
    """Return {image_id: (quaternion wxyz, translation, name)}."""
    images = {}
    with path.open("rb") as stream:
        count = struct.unpack("<Q", stream.read(8))[0]
        for _ in range(count):
            image_id, qw, qx, qy, qz, tx, ty, tz, camera_id = struct.unpack(
                "<idddddddi", stream.read(64))
            name = b""
            while True:
                char = stream.read(1)
                if char == b"\x00":
                    break
                name += char
            point_count = struct.unpack("<Q", stream.read(8))[0]
            stream.read(point_count * 24)          # x, y, point3D_id per observation
            images[image_id] = (np.array([qw, qx, qy, qz]),
                                np.array([tx, ty, tz]),
                                name.decode("utf-8", "replace"))
    return images


def quaternion_to_matrix(q: np.ndarray) -> np.ndarray:
    w, x, y, z = q / np.linalg.norm(q)
    return np.array([
        [1 - 2 * (y * y + z * z), 2 * (x * y - w * z), 2 * (x * z + w * y)],
        [2 * (x * y + w * z), 1 - 2 * (x * x + z * z), 2 * (y * z - w * x)],
        [2 * (x * z - w * y), 2 * (y * z + w * x), 1 - 2 * (x * x + y * y)],
    ])


def main() -> None:
    model = Path(sys.argv[1])
    images_bin = model / "images.bin"
    if not images_bin.is_file():
        raise SystemExit(f"no images.bin in {model}")
    images = read_images_bin(images_bin)

    # COLMAP stores world-to-camera; the camera centre is -R^T * t.
    centres = []
    forwards = []
    names = []
    for _, (q, t, name) in sorted(images.items()):
        rotation = quaternion_to_matrix(q)
        centres.append(-rotation.T @ t)
        forwards.append(rotation.T @ np.array([0.0, 0.0, 1.0]))
        names.append(name)
    centres = np.asarray(centres)
    forwards = np.asarray(forwards)

    centroid = centres.mean(axis=0)
    offsets = centres - centroid
    radii = np.linalg.norm(offsets, axis=1)

    # Fit the plane the cameras lie in; an orbit should be nearly planar.
    _, singular, basis = np.linalg.svd(offsets - offsets.mean(axis=0), full_matrices=False)
    plane = basis[:2]
    normal_spread = float(singular[2] / singular[0]) if singular[0] > 0 else 0.0

    planar = offsets @ plane.T
    angles = np.degrees(np.arctan2(planar[:, 1], planar[:, 0]))
    order = np.argsort(angles)
    sorted_angles = angles[order]
    gaps = np.diff(np.concatenate([sorted_angles, [sorted_angles[0] + 360.0]]))

    # Where the subject is: cameras look at it, so intersect their view rays
    # approximately by averaging points a radius ahead of each camera.
    look_points = centres + forwards * radii.mean()
    subject = look_points.mean(axis=0)
    look_scatter = float(np.linalg.norm(look_points - subject, axis=1).mean())

    report = {
        "model": str(model),
        "cameras": len(centres),
        "azimuthSpanDeg": round(float(sorted_angles.max() - sorted_angles.min()), 2),
        "largestGapDeg": round(float(gaps.max()), 2),
        "medianGapDeg": round(float(np.median(gaps)), 2),
        "coveredAzimuthDeg": round(float(360.0 - gaps.max()), 2),
        "radiusMean": round(float(radii.mean()), 4),
        "radiusStdOverMean": round(float(radii.std() / radii.mean()), 4) if radii.mean() else None,
        "outOfPlaneRatio": round(normal_spread, 4),
        "lookTargetScatterOverRadius": round(look_scatter / radii.mean(), 4) if radii.mean() else None,
        "sortedAzimuthsDeg": [round(float(a), 1) for a in sorted_angles],
    }
    print(json.dumps(report, indent=2))


if __name__ == "__main__":
    main()
