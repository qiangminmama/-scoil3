"""3D Gaussian Splatting trainer for the prompt pipeline (runs on the GPU host).

Inputs (from d3_reconstruct.py):
  --recon DIR   cameras.npz (poses c2w, focals, pps, sizes, names) + points.npz
  --views DIR   the view images named in cameras.npz (recon_in/)
Output:
  --out FILE    standard INRIA binary PLY (opened directly by Spark SplatMesh)
  --out-json    training metrics (psnr on the training views, counts, timing)

Quality stack (per step, see docs/world-model-selfhosted-architecture.md):
  * gsplat DefaultStrategy: adaptive densify (split/clone on high view-space
    gradient) and prune (transparent / oversized Gaussians), periodic opacity reset
  * loss = 0.8 * L1 + 0.2 * (1 - SSIM)  (perceptual term, not pure pixel error)
  * cosine-decayed position learning rate

The DUSt3R cloud seeds the Gaussians; no network access, no third-party API.
"""
import argparse
import json
import math
import os
import time
from pathlib import Path

import numpy as np
import torch
import torch.nn.functional as F
from PIL import Image
from scipy.spatial import cKDTree
from gsplat import rasterization
from gsplat.strategy import DefaultStrategy

C0 = 0.28209479177387814


def load_views(views_dir, names, sizes, calibrated=False):
    """Match DUSt3R's preprocessing exactly: a square view is resized to
    side x side, then centre-cropped to the (H, W) DUSt3R actually used.
    A plain resize to (W, H) would stretch the square view and break the
    camera model the poses were estimated with."""
    frames = []
    for name, (h, w) in zip(names, sizes):
        h, w = int(h), int(w)
        side = max(h, w)
        img = Image.open(os.path.join(views_dir, str(name))).convert("RGB")
        if calibrated:
            if img.size != (w, h):
                img = img.resize((w, h), Image.BICUBIC)
        else:
            img = img.resize((side, side), Image.BICUBIC)
            top, left = (side - h) // 2, (side - w) // 2
            img = img.crop((left, top, left + w, top + h))
        frames.append(np.asarray(img, dtype=np.float32) / 255.0)
    return np.stack(frames)


def sh_init(rgb, device):
    """DUSt3R colours become the DC band; higher bands start at zero."""
    sh = np.zeros((len(rgb), SH_COEFFS, 3), dtype=np.float32)
    sh[:, 0, :] = (np.clip(rgb, 0, 1) - 0.5) / C0
    return torch.tensor(sh, device=device)


def knn_scale(points, k=3):
    tree = cKDTree(points)
    dist, _ = tree.query(points, k=k + 1)
    return dist[:, 1:].mean(1)


def gaussian_window(size=11, sigma=1.5, device="cuda"):
    x = torch.arange(size, dtype=torch.float32, device=device) - size // 2
    g = torch.exp(-(x ** 2) / (2 * sigma ** 2))
    g = g / g.sum()
    return (g[:, None] * g[None, :])[None, None]


def ssim(pred, target, window):
    # pred/target: (1, H, W, 3) in [0,1] -> per-channel SSIM, averaged
    p = pred.permute(0, 3, 1, 2)
    t = target.permute(0, 3, 1, 2)
    c = p.shape[1]
    w = window.expand(c, 1, *window.shape[-2:])
    pad = window.shape[-1] // 2
    mu_p = F.conv2d(p, w, padding=pad, groups=c)
    mu_t = F.conv2d(t, w, padding=pad, groups=c)
    mu_pp, mu_tt, mu_pt = mu_p * mu_p, mu_t * mu_t, mu_p * mu_t
    s_pp = F.conv2d(p * p, w, padding=pad, groups=c) - mu_pp
    s_tt = F.conv2d(t * t, w, padding=pad, groups=c) - mu_tt
    s_pt = F.conv2d(p * t, w, padding=pad, groups=c) - mu_pt
    c1, c2 = 0.01 ** 2, 0.03 ** 2
    m = ((2 * mu_pt + c1) * (2 * s_pt + c2)) / ((mu_pp + mu_tt + c1) * (s_pp + s_tt + c2))
    return m.mean()


SH_DEGREE = 3
SH_COEFFS = (SH_DEGREE + 1) ** 2  # 16 per colour channel


def write_ply(path, means, quats, scales_log, opac_logit, sh):
    """sh: (N, SH_COEFFS, 3). INRIA layout: f_dc = DC term, f_rest = remaining
    coefficients stored channel-major (all R, then all G, then all B)."""
    n = len(means)
    rest = sh[:, 1:, :].transpose(0, 2, 1).reshape(n, -1)  # (N, 3*(K-1))
    fields = [("x", "<f4"), ("y", "<f4"), ("z", "<f4"),
              ("nx", "<f4"), ("ny", "<f4"), ("nz", "<f4"),
              ("f_dc_0", "<f4"), ("f_dc_1", "<f4"), ("f_dc_2", "<f4")]
    fields += [(f"f_rest_{i}", "<f4") for i in range(rest.shape[1])]
    fields += [("opacity", "<f4"),
               ("scale_0", "<f4"), ("scale_1", "<f4"), ("scale_2", "<f4"),
               ("rot_0", "<f4"), ("rot_1", "<f4"), ("rot_2", "<f4"), ("rot_3", "<f4")]
    arr = np.zeros(n, dtype=fields)
    arr["x"], arr["y"], arr["z"] = means[:, 0], means[:, 1], means[:, 2]
    arr["f_dc_0"], arr["f_dc_1"], arr["f_dc_2"] = sh[:, 0, 0], sh[:, 0, 1], sh[:, 0, 2]
    for i in range(rest.shape[1]):
        arr[f"f_rest_{i}"] = rest[:, i]
    arr["opacity"] = opac_logit
    arr["scale_0"], arr["scale_1"], arr["scale_2"] = scales_log[:, 0], scales_log[:, 1], scales_log[:, 2]
    arr["rot_0"], arr["rot_1"], arr["rot_2"], arr["rot_3"] = quats[:, 0], quats[:, 1], quats[:, 2], quats[:, 3]
    header = (
        "ply\nformat binary_little_endian 1.0\n"
        f"element vertex {n}\n"
        + "".join(f"property float {name}\n" for name, _ in fields)
        + "end_header\n"
    ).encode("ascii")
    with open(path, "wb") as fh:
        fh.write(header)
        fh.write(arr.tobytes())


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--recon", required=True)
    ap.add_argument("--views", required=True)
    ap.add_argument("--out", required=True)
    ap.add_argument("--out-json", required=True)
    ap.add_argument("--iters", type=int, default=6000)
    ap.add_argument("--max-points", type=int, default=150000)
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--scale", type=float, default=1.0,
                    help="render at scale x DUSt3R resolution; intrinsics are scaled to match, "
                         "so high-res views are used at full detail")
    ap.add_argument("--holdout-dir", type=Path, help="save render and source pairs for review")
    ap.add_argument("--calibrated", action="store_true", help="views already use the camera intrinsics")
    ap.add_argument("--holdout", type=int, default=0,
                    help="hold out every Nth view from training and report its PSNR; "
                         "trainPsnr only measures the fit to seen views and cannot "
                         "detect a model that memorises instead of reconstructing")
    args = ap.parse_args()

    torch.manual_seed(args.seed)
    np.random.seed(args.seed)
    device = "cuda"
    t0 = time.time()

    cams = np.load(os.path.join(args.recon, "cameras.npz"), allow_pickle=True)
    pts_npz = np.load(os.path.join(args.recon, "points.npz"))
    poses = cams["poses"].astype(np.float64)
    focals = cams["focals"].astype(np.float64) * args.scale
    focal_y = (cams["focal_y"] if "focal_y" in cams.files else cams["focals"]) * args.scale
    pps = cams["pps"].astype(np.float64) * args.scale
    sizes = np.round(cams["sizes"].astype(np.float64) * args.scale).astype(np.int64)
    names = [str(n) for n in cams["names"]]
    H, W = int(sizes[0][0]), int(sizes[0][1])

    gt = torch.tensor(load_views(args.views, names, sizes, args.calibrated), device=device)
    viewmats = torch.tensor(np.linalg.inv(poses), dtype=torch.float32, device=device)

    # round-robin holdout split: every Nth view is reserved, never rendered
    # during optimisation, and evaluated after training
    if args.holdout > 0 and len(names) >= 2 * args.holdout:
        holdout_idx = list(range(0, len(names), args.holdout))
        train_idx = [i for i in range(len(names)) if i not in holdout_idx]
    else:
        holdout_idx, train_idx = [], list(range(len(names)))

    Ks = torch.zeros((len(names), 3, 3), dtype=torch.float32, device=device)
    for i in range(len(names)):
        Ks[i] = torch.tensor(
            [[focals[i], 0, pps[i][0]], [0, focal_y[i], pps[i][1]], [0, 0, 1]],
            dtype=torch.float32, device=device,
        )

    pts = pts_npz["pts"].astype(np.float32)
    cols = pts_npz["cols"].astype(np.float32) / 255.0
    if len(pts) > args.max_points:
        sel = np.random.default_rng(args.seed).choice(len(pts), args.max_points, replace=False)
        pts, cols = pts[sel], cols[sel]
    extent = float(np.percentile(pts, 98, axis=0).max() - np.percentile(pts, 2, axis=0).min())
    scales0 = np.log(np.clip(knn_scale(pts), 1e-5, None))[:, None].repeat(3, 1)

    params = torch.nn.ParameterDict({
        "means": torch.nn.Parameter(torch.tensor(pts, device=device)),
        "quats": torch.nn.Parameter(torch.tensor(np.tile([1.0, 0, 0, 0], (len(pts), 1)),
                                                 dtype=torch.float32, device=device)),
        "scales": torch.nn.Parameter(torch.tensor(scales0, dtype=torch.float32, device=device)),
        "opacities": torch.nn.Parameter(torch.zeros(len(pts), device=device)),
        "colors": torch.nn.Parameter(sh_init(cols, device)),
    })
    lr_means0 = 2e-4 * max(extent, 1e-3)
    optimizers = {
        "means": torch.optim.Adam([params["means"]], lr=lr_means0),
        "quats": torch.optim.Adam([params["quats"]], lr=1e-3),
        "scales": torch.optim.Adam([params["scales"]], lr=5e-3),
        "opacities": torch.optim.Adam([params["opacities"]], lr=5e-2),
        "colors": torch.optim.Adam([params["colors"]], lr=2.5e-3),
    }

    strategy = DefaultStrategy(
        refine_start_iter=500,
        refine_stop_iter=int(args.iters * 0.8),
        reset_every=3000,
        refine_every=100,
        verbose=False,
    )
    strategy.check_sanity(params, optimizers)
    state = strategy.initialize_state()
    window = gaussian_window(device=device)

    def render(v, active_sh=SH_DEGREE):
        k = (active_sh + 1) ** 2
        return rasterization(
            params["means"], F.normalize(params["quats"], dim=-1), torch.exp(params["scales"]),
            torch.sigmoid(params["opacities"]), params["colors"][:, :k],
            viewmats[v:v + 1], Ks[v:v + 1], W, H, sh_degree=active_sh, packed=False,
        )

    torch.cuda.reset_peak_memory_stats()
    for it in range(args.iters):
        v = train_idx[int(torch.randint(0, len(train_idx), (1,)))]
        # position learning rate decays with a cosine schedule (3DGS standard)
        frac = it / max(args.iters - 1, 1)
        optimizers["means"].param_groups[0]["lr"] = lr_means0 * (0.01 + 0.99 * 0.5 * (1 + math.cos(math.pi * frac)))

        active = min(it // 1000, SH_DEGREE)  # 3DGS schedule: add one SH band every 1000 steps
        renders, alphas, info = render(v, active)
        strategy.step_pre_backward(params, optimizers, state, it, info)
        pred = renders[0]
        target = gt[v]
        loss = 0.8 * F.l1_loss(pred, target) + 0.2 * (1 - ssim(pred[None], target[None], window))
        for opt in optimizers.values():
            opt.zero_grad(set_to_none=True)
        loss.backward()
        strategy.step_post_backward(params, optimizers, state, it, info, packed=False)
        for opt in optimizers.values():
            opt.step()
        if it % 500 == 0 or it == args.iters - 1:
            print(f"iter {it} loss {float(loss):.5f} gaussians {len(params['means'])}", flush=True)

    with torch.no_grad():
        psnrs = []
        for v in train_idx:
            r, _, _ = render(v)
            mse = F.mse_loss(r[0], gt[v]).item()
            psnrs.append(10 * np.log10(1.0 / max(mse, 1e-10)))
        holdout_psnrs = []
        if args.holdout_dir is not None:
            args.holdout_dir.mkdir(parents=True, exist_ok=True)
        for v in holdout_idx:
            r, _, _ = render(v)
            mse = F.mse_loss(r[0], gt[v]).item()
            holdout_psnrs.append(10 * np.log10(1.0 / max(mse, 1e-10)))
            if args.holdout_dir is not None:
                for label, view in (("render", r[0]), ("source", gt[v])):
                    pixels = view.clamp(0, 1).mul(255).round().byte().cpu().numpy()
                    Image.fromarray(pixels).save(args.holdout_dir / f"{v:03d}-{label}.png")

    write_ply(
        args.out,
        params["means"].detach().cpu().numpy(),
        F.normalize(params["quats"], dim=-1).detach().cpu().numpy(),
        params["scales"].detach().cpu().numpy(),
        params["opacities"].detach().cpu().numpy(),
        params["colors"].detach().cpu().numpy(),
    )
    metrics = {
        "gaussians": int(len(params["means"])),
        "iters": args.iters,
        "trainPsnr": round(float(np.mean(psnrs)), 2),
        "trainPsnrMin": round(float(np.min(psnrs)), 2),
        "holdoutViews": len(holdout_idx),
        "holdoutPerView": [{"view": names[i], "psnr": round(float(score), 2)}
                           for i, score in zip(holdout_idx, holdout_psnrs)],
        "holdoutPsnr": round(float(np.mean(holdout_psnrs)), 2) if holdout_psnrs else None,
        "views": len(names),
        "vramPeakGB": round(torch.cuda.max_memory_allocated() / 1e9, 2),
        "seconds": round(time.time() - t0, 1),
        "plyMB": round(os.path.getsize(args.out) / 1e6, 1),
        "strategy": "DefaultStrategy",
        "shDegree": SH_DEGREE,
        "loss": "0.8*L1 + 0.2*(1-SSIM)",
    }
    with open(args.out_json, "w", encoding="utf-8") as fh:
        json.dump(metrics, fh, ensure_ascii=False, indent=2)
    print(json.dumps(metrics, ensure_ascii=False), flush=True)
    print("SPLAT_DONE", flush=True)


if __name__ == "__main__":
    main()
