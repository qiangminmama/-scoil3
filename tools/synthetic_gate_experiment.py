"""Does the consistency gate measure the right thing?

Experiment, fully local and synthetic:

  1. Build a small scene (ground plane + three boxes) with flat per-face colours.
  2. Render it from two camera poses that differ by a small orbit step.
  3. Score the pair with the image-space signals from consistency_gate.py
     (NCC + ORB/RANSAC inliers).
  4. Repeat with one box displaced by delta metres, which is what cross-view
     drift looks like: the same object in a slightly different place.
  5. Report how large delta has to be before each signal reacts.

A renderer is included so the experiment has exact ground truth; it is a
z-buffer rasteriser, not a production renderer.

  python tools/synthetic_gate_experiment.py [--out report.json]
"""
import argparse
import json
import sys
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parent))
from consistency_gate import INLIER_MIN, NCC_MIN, inliers_gray, ncc_arrays  # noqa: E402
from depth_warp_views import warp_view  # noqa: E402

W = H = 384
FOV_DEG = 60.0


def camera(azimuth_deg, distance=9.0, height=2.2, target=(0.0, 1.0, 0.0)):
    """World-to-camera matrix (x right, y down, z forward, z>0 in front)."""
    a = np.deg2rad(azimuth_deg)
    eye = np.array([distance * np.sin(a), height, distance * np.cos(a)])
    tgt = np.array(target, dtype=np.float64)
    forward = tgt - eye
    forward /= np.linalg.norm(forward)
    right = np.cross(forward, np.array([0.0, 1.0, 0.0]))
    right /= np.linalg.norm(right)
    down = np.cross(forward, right)
    R = np.stack([right, down, forward])
    t = -R @ eye
    return R, t


def intrinsics(w=W, h=H, fov_deg=FOV_DEG):
    f = 0.5 * w / np.tan(np.deg2rad(fov_deg) / 2)
    return f, f, (w - 1) / 2.0, (h - 1) / 2.0


def scene(shift=(0.0, 0.0, 0.0)):
    """Triangles as (vertices, faces, colours). Ground plus three boxes."""
    verts, faces, cols = [], [], []

    def add_box(cx, cy, cz, sx, sy, sz, colour, offset=(0.0, 0.0, 0.0)):
        ox, oy, oz = offset
        base = len(verts)
        for dx in (-1, 1):
            for dy in (0, 1):
                for dz in (-1, 1):
                    verts.append([cx + dx * sx / 2 + ox, cy + dy * sy + oy, cz + dz * sz / 2 + oz])
        idx = {(dx, dy, dz): base + i
               for i, (dx, dy, dz) in enumerate(
                   [(dx, dy, dz) for dx in (-1, 1) for dy in (0, 1) for dz in (-1, 1)])}
        quads = [
            ([(-1, 1, -1), (1, 1, -1), (1, 1, 1), (-1, 1, 1)], 1.10),  # top
            ([(-1, 0, 1), (1, 0, 1), (1, 1, 1), (-1, 1, 1)], 0.95),
            ([(-1, 0, -1), (1, 0, -1), (1, 1, -1), (-1, 1, -1)], 0.85),
            ([(1, 0, -1), (1, 0, 1), (1, 1, 1), (1, 1, -1)], 0.75),
            ([(-1, 0, -1), (-1, 0, 1), (-1, 1, 1), (-1, 1, -1)], 0.70),
        ]
        for quad, gain in quads:
            a, b, c, d = (idx[k] for k in quad)
            faces.append([a, b, c])
            faces.append([a, c, d])
            c3 = [min(1.0, ch * gain) for ch in colour]
            cols.append(c3)
            cols.append(c3)

    ground = None
    tile = 4.0
    half = 4  # 8x8 tiles of 4 m: 32 m square, split so each quad stays on screen-sized bboxes
    for ix in range(-half, half):
        for iz in range(-half, half):
            base = len(verts)
            x0, z0 = ix * tile, iz * tile
            verts += [[x0, 0.0, z0], [x0 + tile, 0.0, z0],
                      [x0 + tile, 0.0, z0 + tile], [x0, 0.0, z0 + tile]]
            shade = 0.40 + 0.03 * ((ix + iz) % 2)
            faces += [[base, base + 1, base + 2], [base, base + 2, base + 3]]
            cols += [[shade, shade, shade + 0.02], [shade, shade, shade + 0.02]]

    add_box(-2.0, 0.0, 0.6, 1.4, 2.6, 1.4, (0.78, 0.52, 0.36))
    add_box(0.4, 0.0, -1.4, 1.6, 1.7, 1.6, (0.55, 0.66, 0.78))
    add_box(2.6, 0.0, 0.9, 1.2, 3.1, 1.2, (0.72, 0.72, 0.58),
            offset=tuple(shift))
    return (np.asarray(verts, dtype=np.float64), np.asarray(faces, dtype=np.int64),
            np.asarray(cols, dtype=np.float64))


def render(verts, faces, cols, K, R, t, w=W, h=H):
    """z-buffer rasteriser.  Returns (rgb uint8, depth float32)."""
    fx, fy, cx, cy = K
    cam = verts @ R.T + t
    z = cam[:, 2]
    u = fx * cam[:, 0] / np.where(np.abs(z) < 1e-9, 1e-9, z) + cx
    v = fy * cam[:, 1] / np.where(np.abs(z) < 1e-9, 1e-9, z) + cy

    colour = np.zeros((h, w, 3), dtype=np.float64)
    depth = np.full((h, w), np.inf)
    for fi, (i0, i1, i2) in enumerate(faces):
        if z[i0] <= 0.05 or z[i1] <= 0.05 or z[i2] <= 0.05:
            continue
        xs = np.array([u[i0], u[i1], u[i2]])
        ys = np.array([v[i0], v[i1], v[i2]])
        x0, x1 = int(np.floor(xs.min())), int(np.ceil(xs.max()))
        y0, y1 = int(np.floor(ys.min())), int(np.ceil(ys.max()))
        if x1 < 0 or y1 < 0 or x0 >= w or y0 >= h or x1 - x0 > 4000 or y1 - y0 > 4000:
            continue
        x0, x1 = max(x0, 0), min(x1, w - 1)
        y0, y1 = max(y0, 0), min(y1, h - 1)
        if x1 < x0 or y1 < y0:
            continue
        px, py = np.meshgrid(np.arange(x0, x1 + 1) + 0.5, np.arange(y0, y1 + 1) + 0.5)
        d = ((ys[1] - ys[2]) * (xs[0] - xs[2]) + (xs[2] - xs[1]) * (ys[0] - ys[2]))
        if abs(d) < 1e-9:
            continue
        w0 = ((ys[1] - ys[2]) * (px - xs[2]) + (xs[2] - xs[1]) * (py - ys[2])) / d
        w1 = ((ys[2] - ys[0]) * (px - xs[2]) + (xs[0] - xs[2]) * (py - ys[2])) / d
        w2 = 1.0 - w0 - w1
        inside = (w0 >= 0) & (w1 >= 0) & (w2 >= 0)
        if not inside.any():
            continue
        zz = w0 * z[i0] + w1 * z[i1] + w2 * z[i2]
        sub_depth = depth[y0:y1 + 1, x0:x1 + 1]
        better = inside & (zz < sub_depth)
        if not better.any():
            continue
        sub_depth[better] = zz[better]
        sub_col = colour[y0:y1 + 1, x0:x1 + 1]
        sub_col[better] = cols[fi]
    rgb = (np.clip(colour, 0, 1) * 255).astype(np.uint8)
    return rgb, depth


def grey(rgb):
    return (0.299 * rgb[:, :, 0] + 0.587 * rgb[:, :, 1] + 0.114 * rgb[:, :, 2]).astype(np.float32)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--out", default=None)
    args = ap.parse_args()

    K = intrinsics()
    R_a, t_a = camera(0.0)
    R_b, t_b = camera(4.0)
    R_ab = R_b @ R_a.T
    t_ab = t_b - R_ab @ t_a

    verts, faces, cols = scene()
    rgb_a, depth_a = render(verts, faces, cols, K, R_a, t_a)
    base_grey = grey(rgb_a)

    rows = []
    for shift_m in (0.0, 0.02, 0.05, 0.1, 0.2, 0.4, 1.0):
        v2, f2, c2 = scene(shift=(shift_m, 0.0, 0.0))
        rgb_b, depth_b = render(v2, f2, c2, K, R_b, t_b)
        b = grey(rgb_b)
        ncc, _ = ncc_arrays(base_grey, b)
        inl, n, model = inliers_gray(rgb_a, rgb_b)
        warped, mask = warp_view(rgb_a, depth_a, K, R_ab, t_ab, edge_tau=1e9)
        wg = grey(warped)
        keep = mask
        if keep.sum() < 100:
            repro_ncc, repro_mae = 0.0, 1.0
        else:
            repro_ncc = ncc_arrays(wg[keep], b[keep])[0]
            repro_mae = float(np.abs(wg[keep] - b[keep]).mean() / 255.0)
        rows.append({"shift_m": shift_m, "pair_ncc": round(ncc, 4),
                     "pair_inlier_ratio": round(inl, 4), "pair_matches": n, "pair_model": model,
                     "reprojection_ncc": round(repro_ncc, 4),
                     "reprojection_mae": round(repro_mae, 4),
                     "coverage": round(float(keep.mean()), 4)})
        print(f"shift={shift_m:4.2f} m  pair: ncc={ncc:.3f} inl={inl:.3f} ({model})   "
              f"reprojection: ncc={repro_ncc:.3f} mae={repro_mae:.3f}", flush=True)

    baseline = rows[0]
    first_pair_ncc_drop = next((r["shift_m"] for r in rows[1:]
                                if baseline["pair_ncc"] - r["pair_ncc"] > 0.05), None)
    first_pair_inlier_drop = next((r["shift_m"] for r in rows[1:]
                                   if baseline["pair_inlier_ratio"] - r["pair_inlier_ratio"] > 0.10), None)
    first_repro_drop = next((r["shift_m"] for r in rows[1:]
                             if baseline["reprojection_ncc"] - r["reprojection_ncc"] > 0.05), None)
    first_repro_mae = next((r["shift_m"] for r in rows[1:]
                            if r["reprojection_mae"] - baseline["reprojection_mae"] > 0.02), None)
    report = {"resolution": [W, H], "fov_deg": FOV_DEG,
              "poses": {"a_azimuth_deg": 0.0, "b_azimuth_deg": 4.0},
              "thresholds": {"ncc_min": NCC_MIN, "inlier_min": INLIER_MIN},
              "detection": {"pair_ncc_by_0.05": first_pair_ncc_drop,
                            "pair_inliers_by_0.10": first_pair_inlier_drop,
                            "reprojection_ncc_by_0.05": first_repro_drop,
                            "reprojection_mae_by_0.02": first_repro_mae},
              "rows": rows}
    if args.out:
        Path(args.out).write_text(json.dumps(report, indent=2), encoding="utf-8")
    print("EXPERIMENT_DONE detection", report["detection"])


if __name__ == "__main__":
    main()
