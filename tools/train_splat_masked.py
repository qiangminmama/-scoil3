"""3D Gaussian Splatting trainer with 2D foreground masks (GPU host).

This is the known-pose SV3D path: no SfM, no MVS, no visual hull.  The masks
only do two jobs:
  * weight the photometric loss so the white studio background is not modelled
  * supervise alpha so empty pixels stay empty

The Gaussian ball init radius comes from known_pose_recon.py; it is *not* a
surface reconstruction.
"""
import argparse
import json
import math
import os
import time

import numpy as np
import torch
import torch.nn.functional as F
from PIL import Image
from scipy.spatial import cKDTree
from gsplat import rasterization
from gsplat.strategy import DefaultStrategy, MCMCStrategy

C0 = 0.28209479177387814


def load_views(views_dir, names, sizes, mode="plain"):
    frames = []
    for name, (h, w) in zip(names, sizes):
        h, w = int(h), int(w)
        img = Image.open(os.path.join(views_dir, str(name))).convert("RGB")
        if mode == "dust3r":
            side = max(h, w)
            img = img.resize((side, side), Image.BICUBIC)
            top, left = (side - h) // 2, (side - w) // 2
            img = img.crop((left, top, left + w, top + h))
        else:
            img = img.resize((w, h), Image.BICUBIC)
        frames.append(np.asarray(img, dtype=np.float32) / 255.0)
    return np.stack(frames)


def load_masks(mask_dir, names, sizes, mode="plain"):
    masks = []
    for name, (h, w) in zip(names, sizes):
        h, w = int(h), int(w)
        m = Image.open(os.path.join(mask_dir, str(name))).convert("L")
        if mode == "dust3r":
            side = max(h, w)
            m = m.resize((side, side), Image.BILINEAR)
            top, left = (side - h) // 2, (side - w) // 2
            m = m.crop((left, top, left + w, top + h))
        else:
            m = m.resize((w, h), Image.BILINEAR)
        masks.append(np.asarray(m, dtype=np.float32) / 255.0)
    return np.stack(masks)[..., None]


def sh_init(rgb, device):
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
SH_COEFFS = (SH_DEGREE + 1) ** 2


def write_ply(path, means, quats, scales_log, opac_logit, sh):
    n = len(means)
    rest = sh[:, 1:, :].transpose(0, 2, 1).reshape(n, -1)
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
    ap.add_argument("--masks", required=True)
    ap.add_argument("--out", required=True)
    ap.add_argument("--out-json", required=True)
    ap.add_argument("--iters", type=int, default=8000)
    ap.add_argument("--max-points", type=int, default=150000)
    ap.add_argument("--strategy", default="default", choices=["default", "mcmc"])
    ap.add_argument("--cap-max", type=int, default=1500000)
    ap.add_argument("--view-mode", default="plain", choices=["dust3r", "plain"])
    ap.add_argument("--bg", default="white", choices=["white", "black", "random"])
    ap.add_argument("--alpha-weight", type=float, default=0.1)
    ap.add_argument("--fg-weight", type=float, default=1.0)
    ap.add_argument("--bg-weight", type=float, default=0.05)
    ap.add_argument("--sh-degree", type=int, default=3, choices=[0, 1, 2, 3])
    ap.add_argument("--init-opacity", type=float, default=-4.0,
                    help="logit; -4 is very transparent, -2 is a normal 0.12 start")
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--scale", type=float, default=1.0)
    ap.add_argument("--holdout", default="",
                    help="comma-separated view indices kept out of training (QA only)")
    args = ap.parse_args()

    torch.manual_seed(args.seed)
    np.random.seed(args.seed)
    device = "cuda"
    t0 = time.time()

    cams = np.load(os.path.join(args.recon, "cameras.npz"), allow_pickle=True)
    pts_npz = np.load(os.path.join(args.recon, "points.npz"))
    poses = cams["poses"].astype(np.float64)
    focals = cams["focals"].astype(np.float64) * args.scale
    pps = cams["pps"].astype(np.float64) * args.scale
    sizes = np.round(cams["sizes"].astype(np.float64) * args.scale).astype(np.int64)
    names = [str(n) for n in cams["names"]]
    H, W = int(sizes[0][0]), int(sizes[0][1])

    gt = torch.tensor(load_views(args.views, names, sizes, args.view_mode), device=device)
    mask = torch.tensor(load_masks(args.masks, names, sizes, args.view_mode), device=device)
    viewmats = torch.tensor(np.linalg.inv(poses), dtype=torch.float32, device=device)
    Ks = torch.zeros((len(names), 3, 3), dtype=torch.float32, device=device)
    for i in range(len(names)):
        Ks[i] = torch.tensor(
            [[focals[i], 0, pps[i][0]], [0, focals[i], pps[i][1]], [0, 0, 1]],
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
        "opacities": torch.nn.Parameter(torch.full((len(pts),), args.init_opacity, device=device)),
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

    if args.strategy == "mcmc":
        strategy = MCMCStrategy(
            cap_max=args.cap_max,
            refine_start_iter=500,
            refine_stop_iter=int(args.iters * 0.8),
            refine_every=100,
            verbose=False,
        )
    else:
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

    def bg_tensor():
        if args.bg == "white":
            return torch.ones((1, 3), device=device)
        if args.bg == "black":
            return torch.zeros((1, 3), device=device)
        return torch.rand((1, 3), device=device) * 0.8 + 0.1

    def render(v, bg, active_sh=None):
        if active_sh is None:
            active_sh = args.sh_degree
        k = (active_sh + 1) ** 2
        return rasterization(
            params["means"], F.normalize(params["quats"], dim=-1), torch.exp(params["scales"]),
            torch.sigmoid(params["opacities"]), params["colors"][:, :k],
            viewmats[v:v + 1], Ks[v:v + 1], W, H, sh_degree=active_sh, packed=False,
            backgrounds=bg, rasterize_mode="antialiased",
        )

    holdout = sorted({int(x) for x in args.holdout.split(",") if x.strip() != ""})
    train_idx = [i for i in range(len(names)) if i not in set(holdout)]
    if not train_idx:
        raise SystemExit("holdout covers every view")
    if holdout:
        print(f"holdout views {holdout}", flush=True)

    torch.cuda.reset_peak_memory_stats()
    for it in range(args.iters):
        v = train_idx[int(torch.randint(0, len(train_idx), (1,)))]
        frac = it / max(args.iters - 1, 1)
        optimizers["means"].param_groups[0]["lr"] = lr_means0 * (0.01 + 0.99 * 0.5 * (1 + math.cos(math.pi * frac)))

        active = min(it // 1000, args.sh_degree)
        bg = bg_tensor()
        renders, alphas, info = render(v, bg, active)
        strategy.step_pre_backward(params, optimizers, state, it, info)
        pred = renders[0]
        m = mask[v]
        target = gt[v] * m + bg[0] * (1.0 - m)
        w = args.bg_weight + (args.fg_weight - args.bg_weight) * m
        l1 = (torch.abs(pred - target) * w).sum() / w.sum().clamp_min(1e-6)
        loss = 0.8 * l1 + 0.2 * (1 - ssim(pred[None], target[None], window))
        loss = loss + args.alpha_weight * F.l1_loss(alphas[0], m)
        for opt in optimizers.values():
            opt.zero_grad(set_to_none=True)
        loss.backward()
        if args.strategy == "mcmc":
            strategy.step_post_backward(params, optimizers, state, it, info,
                                        lr=optimizers["means"].param_groups[0]["lr"])
        else:
            strategy.step_post_backward(params, optimizers, state, it, info)
        for opt in optimizers.values():
            opt.step()
        if it % 500 == 0 or it == args.iters - 1:
            print(f"iter {it} loss {float(loss):.5f} gaussians {len(params['means'])}", flush=True)

    white = torch.ones((1, 3), device=device)
    with torch.no_grad():
        psnrs, ious = [], []
        for v in range(len(names)):
            r, a, _ = render(v, white)
            mse = F.mse_loss(r[0], gt[v]).item()
            psnrs.append(10 * np.log10(1.0 / max(mse, 1e-10)))
            pred_b = (a[0, ..., 0] > 0.5).float()
            gt_b = (mask[v, ..., 0] > 0.5).float()
            inter = (pred_b * gt_b).sum().item()
            union = ((pred_b + gt_b) > 0).sum().item()
            ious.append(inter / max(union, 1.0))

    def mean_at(idx):
        return float(np.mean([psnrs[i] for i in idx])) if idx else float("nan")

    def mean_iou_at(idx):
        return float(np.mean([ious[i] for i in idx])) if idx else float("nan")

    psnr_train = mean_at(train_idx)
    psnr_hold = mean_at(holdout)
    iou_train = mean_iou_at(train_idx)
    iou_hold = mean_iou_at(holdout)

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
        "trainPsnr": round(psnr_train, 2) if train_idx else -1,
        "trainPsnrMin": round(float(np.min([psnrs[i] for i in train_idx])), 2),
        "holdoutPsnr": round(psnr_hold, 2) if holdout else None,
        "maskIou": round(iou_train, 4),
        "holdoutMaskIou": round(iou_hold, 4) if holdout else None,
        "holdout": holdout,
        "views": len(names),
        "vramPeakGB": round(torch.cuda.max_memory_allocated() / 1e9, 2),
        "seconds": round(time.time() - t0, 1),
        "plyMB": round(os.path.getsize(args.out) / 1e6, 1),
        "strategy": args.strategy,
        "bg": args.bg,
        "alphaWeight": args.alpha_weight,
        "fgWeight": args.fg_weight,
        "bgWeight": args.bg_weight,
        "initOpacity": args.init_opacity,
        "shDegree": args.sh_degree,
        "loss": "masked 0.8*L1 + 0.2*(1-SSIM) + alpha*L1",
    }
    with open(args.out_json, "w", encoding="utf-8") as fh:
        json.dump(metrics, fh, ensure_ascii=False, indent=2)
    print(json.dumps(metrics, ensure_ascii=False), flush=True)
    print("SPLAT_DONE", flush=True)


if __name__ == "__main__":
    main()
