"""DUSt3R reconstruction with explicit inputs/outputs (used by the prompt pipeline).

Usage:
  python d3_reconstruct.py --images DIR --out DIR --weights DIR [--size 512] [--niter 300]

Writes out/scene.ply, out/scene_preview.png and out/recon.json (metrics).
"""
import argparse
import glob
import json
import os
import sys
import time

import numpy as np
import torch
from scipy.spatial import cKDTree

sys.path.insert(0, "/opt/wm/src/dust3r")
import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402

from dust3r.cloud_opt import GlobalAlignerMode, global_aligner  # noqa: E402
from dust3r.image_pairs import make_pairs  # noqa: E402
from dust3r.inference import inference  # noqa: E402
from dust3r.model import AsymmetricCroCo3DStereo  # noqa: E402
from dust3r.utils.image import load_images  # noqa: E402


def view_overlap(clouds, frac=0.01, max_points=25000, seed=0):
    """Fraction of each view's points that has a neighbour from another view.

    Independently generated "views" of the same prompt do not overlap in 3D, so
    this separates a real multi-view capture from four unrelated images even when
    the alignment loss looks fine.
    """
    rng = np.random.default_rng(seed)
    sampled = []
    for pts in clouds:
        pts = pts[np.isfinite(pts).all(1)]
        if len(pts) > max_points:
            pts = pts[rng.choice(len(pts), max_points, replace=False)]
        sampled.append(pts)
    if len(sampled) < 2 or any(len(c) == 0 for c in sampled):
        return 0.0

    allpts = np.concatenate(sampled)
    extent = np.percentile(allpts, 98, axis=0) - np.percentile(allpts, 2, axis=0)
    thresh = float(np.linalg.norm(extent)) * frac
    hits = total = 0
    for i, cloud in enumerate(sampled):
        others = np.concatenate([c for j, c in enumerate(sampled) if j != i])
        dist, _ = cKDTree(others).query(cloud, k=1)
        hits += int((dist < thresh).sum())
        total += len(cloud)
    return hits / max(total, 1)


def to_uint8(arr) -> np.ndarray:
    arr = np.asarray(arr)
    if arr.ndim == 4:
        arr = arr[0]
    if arr.ndim == 3 and arr.shape[0] == 3 and arr.shape[-1] != 3:
        arr = arr.transpose(1, 2, 0)
    if arr.dtype != np.uint8:
        arr = arr.astype(np.float32)
        if arr.min() < -0.05:
            arr = (arr + 1.0) * 127.5
        elif arr.max() <= 1.05:
            arr = arr * 255.0
        arr = np.clip(arr, 0, 255).astype(np.uint8)
    return arr


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--images", required=True)
    ap.add_argument("--out", required=True)
    ap.add_argument("--weights", default="/opt/wm/weights/dust3r_model")
    ap.add_argument("--size", type=int, default=512)
    ap.add_argument("--niter", type=int, default=300)
    ap.add_argument("--graph", default="complete",
                    help="DUSt3R scene graph: 'complete' (all pairs) or 'swin-N' (each view "
                         "paired with N neighbours); swin keeps >20 views inside 10GB VRAM")
    args = ap.parse_args()

    os.makedirs(args.out, exist_ok=True)
    paths = sorted(glob.glob(os.path.join(args.images, "*.jpg")) + glob.glob(os.path.join(args.images, "*.png")))
    metrics = {"images": len(paths), "inputs": [os.path.basename(p) for p in paths]}
    print(f"[1/4] {len(paths)} images", flush=True)
    if len(paths) < 2:
        raise SystemExit("need at least 2 images")

    device = "cuda"
    t0 = time.time()
    model = AsymmetricCroCo3DStereo.from_pretrained(args.weights).to(device).eval()
    metrics["modelLoadSeconds"] = round(time.time() - t0, 2)

    images = load_images(paths, size=args.size)
    pairs = make_pairs(images, scene_graph=args.graph, prefilter=None, symmetrize=True)
    metrics["graph"] = args.graph
    metrics["pairs"] = len(pairs)

    torch.cuda.reset_peak_memory_stats()
    t1 = time.time()
    output = inference(pairs, model, device, batch_size=1, verbose=False)
    torch.cuda.synchronize()
    metrics["pairInferenceSeconds"] = round(time.time() - t1, 2)

    t2 = time.time()
    scene = global_aligner(output, device=device, mode=GlobalAlignerMode.PointCloudOptimizer)
    loss = scene.compute_global_alignment(init="mst", niter=args.niter, schedule="cosine", lr=0.01)
    torch.cuda.synchronize()
    metrics["alignSeconds"] = round(time.time() - t2, 2)
    metrics["alignLoss"] = round(float(loss), 5)
    metrics["vramPeakGB"] = round(torch.cuda.max_memory_allocated() / 1e9, 2)

    pts3d, imgs = scene.get_pts3d(), scene.imgs
    # dust3r's own mask thresholds confidence at a fixed 1.5, which is too strict
    # for synthesised views (Zero123++ confidences sit around 0.02-0.4) and yields
    # an empty cloud.  Keep the top 60% most confident pixels per view instead,
    # falling back to everything if that still comes out empty.
    confs = scene.get_conf()
    masks = []
    for c in confs:
        flat = c.detach().float().flatten()
        q = torch.nanquantile(flat, 0.4)
        m = (c > q) & torch.isfinite(c)
        if int(m.sum()) == 0:
            m = torch.isfinite(c)
        masks.append(m)
    print("mask true per view:", [int(m.sum()) for m in masks], flush=True)

    all_pts, all_cols = [], []
    for pts, mask, im in zip(pts3d, masks, imgs):
        p = pts.detach().cpu().numpy().reshape(-1, 3)
        m = mask.detach().cpu().numpy().reshape(-1).astype(bool)
        c = to_uint8(im).reshape(-1, 3)
        all_pts.append(p[m])
        all_cols.append(c[m])
    pts = np.concatenate(all_pts)
    cols = np.concatenate(all_cols).astype(np.uint8)

    overlap = view_overlap(all_pts)
    metrics["overlap"] = round(float(overlap), 3)

    finite = np.isfinite(pts).all(1)
    pts, cols = pts[finite], cols[finite]

    # camera poses/intrinsics for the 3DGS trainer (train_splat.py); sizes are the
    # DUSt3R working resolution, which the trainer resizes the views to
    poses = scene.get_im_poses().detach().cpu().numpy()
    focals = scene.get_focals().detach().cpu().numpy().reshape(-1)
    pps = scene.get_principal_points().detach().cpu().numpy()
    sizes = np.array([np.asarray(im).shape[:2] for im in imgs], dtype=np.int32)
    np.savez(os.path.join(args.out, "cameras.npz"), poses=poses, focals=focals, pps=pps, sizes=sizes,
             names=np.array(metrics["inputs"]))
    np.savez(os.path.join(args.out, "points.npz"), pts=pts.astype(np.float32), cols=cols.astype(np.uint8))
    metrics["points"] = int(len(pts))
    if len(pts) < 1000:
        metrics["quality"] = "fail"
        metrics["reason"] = "too few valid points"
    else:
        span = np.percentile(pts, [2, 98], axis=0)
        extent = span[1] - span[0]
        metrics["extent"] = [round(float(x), 4) for x in extent]
        aspect = float(extent.max() / max(extent.min(), 1e-6))
        metrics["aspect"] = round(aspect, 2)
        if overlap < 0.30:
            metrics["quality"] = "fail"
            metrics["reason"] = (
                f"cross-view overlap {overlap:.2f} < 0.30: the images are not views of one scene"
            )
        elif overlap < 0.55 or metrics["alignLoss"] > 0.10 or aspect > 25:
            metrics["quality"] = "low"
            metrics["reason"] = "weak overlap, high alignment loss or degenerate extent"
        else:
            metrics["quality"] = "ok"

    ply = os.path.join(args.out, "scene.ply")
    with open(ply, "w") as fh:
        fh.write("ply\nformat ascii 1.0\n")
        fh.write(f"element vertex {len(pts)}\n")
        fh.write("property float x\nproperty float y\nproperty float z\n")
        fh.write("property uchar red\nproperty uchar green\nproperty uchar blue\n")
        fh.write("end_header\n")
        for (x, y, z), (r, g, b) in zip(pts, cols):
            fh.write(f"{x:.5f} {y:.5f} {z:.5f} {r} {g} {b}\n")

    if len(pts) > 2000:
        rng = np.random.default_rng(0)
        sel = rng.choice(len(pts), min(200000, len(pts)), replace=False)
        sample = pts[sel] - np.median(pts[sel], axis=0)
        sample = sample / max(np.percentile(np.abs(sample), 98).max(), 1e-6)
        col = cols[sel] / 255.0
        fig = plt.figure(figsize=(18, 9), facecolor="white")
        for k, azim in enumerate((-70, 110), start=1):
            ax = fig.add_subplot(1, 2, k, projection="3d", facecolor="white")
            ax.scatter(sample[:, 0], sample[:, 1], sample[:, 2], c=col, s=0.8, marker=".", linewidths=0, depthshade=False)
            ax.view_init(elev=14, azim=azim)
            ax.set_box_aspect((1, 1, 1))
            ax.set_axis_off()
        fig.tight_layout(pad=0)
        fig.savefig(os.path.join(args.out, "scene_preview.png"), dpi=100, facecolor="white")

    with open(os.path.join(args.out, "recon.json"), "w", encoding="utf-8") as fh:
        json.dump(metrics, fh, ensure_ascii=False, indent=2)
    print(json.dumps(metrics, ensure_ascii=False), flush=True)
    print("RECON_DONE", flush=True)


if __name__ == "__main__":
    main()
