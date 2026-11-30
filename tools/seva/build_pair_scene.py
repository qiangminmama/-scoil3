"""Build a SEVA two-reference scene from a calibrated photo set (COLMAP TXT model).

Given every photo's camera pose, this picks the photo nearest a chosen "front"
view, the photo nearest the opposite side, and a ring of target cameras, then
writes what tools/seva/run_pair_a.py expects plus ground-truth crops of every
target for scoring. Poses come from SfM, so the two references are geometrically
consistent by construction; nothing has to be aligned by hand.

Usage:
  python tools/seva/build_pair_scene.py --model <colmap-txt-dir> --images <dir> --out <dir> \
      [--reference vNNN.jpg] [--back vNNN.jpg] [--size 576] [--targets 24]

Without --reference it only writes poses.json and an azimuth strip, for choosing
the front photo. c2w is OpenCV camera-to-world, recentered on the front camera.

Each image is undistorted to a pinhole, centre-cropped to a square and resized,
because SEVA's cost per frame grows with the latent token count and the 10 GB
card only fits the square 576 operating point that the product pipeline validated.
"""
from __future__ import annotations

import argparse
import json
import math
from pathlib import Path

import cv2
import numpy as np


def read_model(model):
    """Return (cameras, images, points, centre hint) from COLMAP TXT files or model.json."""
    model = Path(model)
    if model.suffix == ".json":
        data = json.loads(model.read_text(encoding="utf-8"))
        cameras = {c["id"]: {"model": {1: "PINHOLE", 4: "OPENCV"}.get(c["model_id"], str(c["model_id"])),
                             "width": c["width"], "height": c["height"], "params": c["params"]}
                   for c in data["cameras"]}
        return cameras, data["images"], None, np.array(data["points_median"])
    model_dir = model
    cameras = {}
    for line in (model_dir / "cameras.txt").read_text().splitlines():
        if line.startswith("#") or not line.strip():
            continue
        parts = line.split()
        cameras[int(parts[0])] = {"model": parts[1], "width": int(parts[2]), "height": int(parts[3]),
                                  "params": [float(p) for p in parts[4:]]}
    images, points = [], []
    lines = (model_dir / "images.txt").read_text().splitlines()
    for i, line in enumerate(lines):
        if line.startswith("#") or not line.strip():
            continue
        parts = line.split()
        if len(parts) >= 10 and parts[0].isdigit():
            images.append({"id": int(parts[0]), "qvec": [float(p) for p in parts[1:5]],
                           "tvec": [float(p) for p in parts[5:8]],
                           "camera_id": int(parts[8]), "name": parts[9]})
    points_file = model_dir / "points3D.txt"
    if points_file.is_file():
        for line in points_file.read_text().splitlines():
            if line.startswith("#") or not line.strip():
                continue
            parts = line.split()
            points.append([float(p) for p in parts[1:4]])
    return cameras, images, (np.array(points) if points else None), None


def quat_to_rotmat(q):
    w, x, y, z = q
    return np.array([
        [1 - 2 * (y * y + z * z), 2 * (x * y - w * z), 2 * (x * z + w * y)],
        [2 * (x * y + w * z), 1 - 2 * (x * x + z * z), 2 * (y * z - w * x)],
        [2 * (x * z - w * y), 2 * (y * z + w * x), 1 - 2 * (x * x + y * y)],
    ])


def wrap180(deg):
    return (deg + 180.0) % 360.0 - 180.0


def pinhole_square(img, cam, size):
    """Undistort, centre-crop to a square, resize; return the image and its new K."""
    fx, fy, cx, cy = cam["params"][:4]
    K = np.array([[fx, 0, cx], [0, fy, cy], [0, 0, 1]])
    if cam["model"] == "OPENCV":
        img = cv2.undistort(img, K, np.array(cam["params"][4:8]))
    elif cam["model"] != "PINHOLE":
        raise SystemExit(f"unsupported camera model {cam['model']}")
    h, w = img.shape[:2]
    side = min(h, w)
    x0, y0 = (w - side) // 2, (h - side) // 2
    img = img[y0:y0 + side, x0:x0 + side]
    scale = size / side
    img = cv2.resize(img, (size, size), interpolation=cv2.INTER_AREA)
    K = np.array([[fx * scale, 0, (cx - x0) * scale], [0, fy * scale, (cy - y0) * scale], [0, 0, 1]])
    return img, K


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--model", required=True, help="COLMAP TXT model directory")
    ap.add_argument("--images", required=True, help="directory with the calibrated photos")
    ap.add_argument("--out", required=True)
    ap.add_argument("--reference", help="file name of the front photo")
    ap.add_argument("--back", help="file name of the back photo (default: nearest the opposite bearing)")
    ap.add_argument("--size", type=int, default=576)
    ap.add_argument("--targets", type=int, default=24)
    ap.add_argument("--name", default="pair")
    args = ap.parse_args()

    model_dir, image_dir, out = Path(args.model), Path(args.images), Path(args.out)
    out.mkdir(parents=True, exist_ok=True)
    cameras, images, points, centre_hint = read_model(model_dir)
    if not images:
        raise SystemExit("no registered images in the model")

    c2ws, centers, ups = [], [], []
    for image in images:
        rot = quat_to_rotmat(image["qvec"])
        c2w = np.eye(4)
        c2w[:3, :3], c2w[:3, 3] = rot.T, -rot.T @ np.array(image["tvec"])
        c2ws.append(c2w)
        centers.append(c2w[:3, 3])
        ups.append(-rot[1])  # OpenCV camera y points down
    c2ws, centers = np.array(c2ws), np.array(centers)
    # The scene centre is the robust centre of the structure itself; cameras are
    # not spread evenly enough for their own mean to stand in for it.
    centre = (centre_hint if centre_hint is not None
              else np.median(points, axis=0) if points is not None and len(points)
              else centers.mean(0))
    up = np.mean(ups, axis=0)
    up /= np.linalg.norm(up)

    def azimuths(reference_center):
        e1 = reference_center - centre
        e1 -= np.dot(e1, up) * up
        e1 /= np.linalg.norm(e1)
        e2 = np.cross(up, e1)
        v = centers - centre
        return np.degrees(np.arctan2(v @ e2, v @ e1)), e1

    distances = np.linalg.norm(centers - centre, axis=1)
    heights = (centers - centre) @ up

    if not args.reference:
        # Explore mode: order the photos around the scene starting from whichever
        # camera is closest to the median distance, and label each with its bearing.
        start = int(np.argmin(np.abs(distances - np.median(distances))))
        az, _ = azimuths(centers[start])
        order = np.argsort(az)
        poses = [{"file": images[i]["name"], "azimuth_deg": round(float(az[i]), 1),
                  "distance": round(float(distances[i]), 3)} for i in order]
        (out / "explore.json").write_text(json.dumps(poses, indent=1), encoding="utf-8")
        cell, label, cols = 180, 18, 8
        rows = math.ceil(len(order) / cols)
        sheet = np.full((rows * (cell + label) + 4, cols * (cell + 4) + 4, 3), 24, np.uint8)
        for k, i in enumerate(order):
            img = cv2.imread(str(image_dir / images[i]["name"]))
            img = cv2.resize(img, (cell, cell), interpolation=cv2.INTER_AREA)
            x, y = 4 + (k % cols) * (cell + 4), 4 + (k // cols) * (cell + label)
            sheet[y:y + cell, x:x + cell] = img
            cv2.putText(sheet, f"{images[i]['name'][:11]} {az[i]:+.0f}", (x, y + cell + 14),
                        cv2.FONT_HERSHEY_SIMPLEX, 0.38, (255, 220, 120), 1, cv2.LINE_AA)
        cv2.imwrite(str(out / "azimuth-strip.jpg"), sheet)
        print(f"{len(images)} registered photos; strip and explore.json written to {out}")
        print(f"distance to centre: min {distances.min():.2f} median {np.median(distances):.2f} max {distances.max():.2f}")
        return

    names = [image["name"] for image in images]
    front = names.index(args.reference)
    az, _ = azimuths(centers[front])
    if args.back:
        back = names.index(args.back)
    else:
        # The opposite side is +-180 degrees; nearest in bearing, then similar distance.
        back_cost = np.abs(wrap180(az - 180.0)) + 10.0 * np.abs(distances - distances[front]) / distances[front]
        back = int(np.argmin(np.where(np.arange(len(names)) == front, np.inf, back_cost)))

    # Target bearings are spread evenly, but only where a real photo exists nearby
    # (to score against) and away from both references (those cameras are not rendered).
    others = [i for i in range(len(names)) if i not in (front, back)]
    reference_bearings = [0.0, float(wrap180(az[back]))]
    grid = np.arange(-179.5, 180.0, 1.0)
    covered = [g for g in grid
               if np.abs(wrap180(az[others] - g)).min() <= 5.0
               and all(abs(wrap180(g - r)) > 7.0 for r in reference_bearings)]
    if len(covered) < args.targets:
        raise SystemExit(f"only {len(covered)} bearings have a photo to score against; fewer than {args.targets} targets")
    wanted = np.array(covered)[np.round(np.linspace(0, len(covered) - 1, args.targets)).astype(int)]
    targets, taken = [], {front, back}
    for angle in wanted:
        cost = np.abs(wrap180(az - angle)) + 10.0 * np.abs(distances - distances[front]) / distances[front]
        cost[list(taken)] = np.inf
        pick = int(np.argmin(cost))
        taken.add(pick)
        targets.append({"index": images[pick]["name"], "azimuth_deg": round(float(wrap180(az[pick])), 1),
                        "photo": pick, "wanted_deg": round(float(angle), 1)})

    origin = centers[front]

    def entry(photo, K):
        c2w = c2ws[photo].copy()
        c2w[:3, 3] -= origin
        return {"c2w": c2w.tolist(), "K": K.tolist()}

    (out / "gt").mkdir(exist_ok=True)
    gt = []
    for k, target in enumerate(targets):
        photo = target["photo"]
        img = cv2.imread(str(image_dir / images[photo]["name"]))
        img, K = pinhole_square(img, cameras[images[photo]["camera_id"]], args.size)
        cv2.imwrite(str(out / "gt" / f"t{k:02d}.png"), img)
        gt.append({"file": f"gt/t{k:02d}.png", **entry(photo, K), "azimuth_deg": target["azimuth_deg"],
                   "wanted_deg": target["wanted_deg"], "photo": images[photo]["name"]})

    refs = {}
    for role, photo in (("front", front), ("back", back)):
        img = cv2.imread(str(image_dir / images[photo]["name"]))
        img, K = pinhole_square(img, cameras[images[photo]["camera_id"]], args.size)
        refs[role] = (img, entry(photo, K), photo)

    for variant, roles in (("front", ("front",)), ("front-back", ("front", "back"))):
        scene_dir = out / variant
        scene_dir.mkdir(exist_ok=True)
        inputs = []
        for n, role in enumerate(roles):
            cv2.imwrite(str(scene_dir / f"{n:03d}.png"), refs[role][0])
            inputs.append({"file": f"{n:03d}.png", "c2w": refs[role][1]["c2w"], "K": refs[role][1]["K"]})
        scene = {"name": f"{args.name}-{variant}",
                 "inputs": inputs,
                 "targets": [{"c2w": g["c2w"], "K": g["K"]} for g in gt]}
        (scene_dir / "scene.json").write_text(json.dumps(scene, indent=1), encoding="utf-8")

    selection = {
        "reference": args.reference, "back_reference": args.back,
        "front": {"photo": images[front]["name"], "azimuth_deg": 0.0, "distance": round(float(distances[front]), 3)},
        "back": {"photo": images[back]["name"], "azimuth_deg": round(float(wrap180(az[back])), 1),
                 "distance": round(float(distances[back]), 3)},
        "targets": gt, "size": args.size,
        "registered": len(images),
        "covered_bearings": round(len(covered) / 360.0, 3),
        "mean_up_error_deg": round(float(np.degrees(np.arccos(np.clip(ups @ up, -1, 1))).mean()), 2),
    }
    (out / "selection.json").write_text(json.dumps(selection, indent=1), encoding="utf-8")
    print(json.dumps({k: v for k, v in selection.items() if k != "targets"}, indent=1))
    print("target bearings:", [t["azimuth_deg"] for t in gt])
    print("worst bearing miss:", round(max(abs(t["azimuth_deg"] - t["wanted_deg"]) for t in gt), 1), "deg")
    print("scenes written to", out)


if __name__ == "__main__":
    main()
