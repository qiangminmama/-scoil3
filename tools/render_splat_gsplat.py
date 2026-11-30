"""Render an INRIA 3DGS PLY with gsplat (GPU host) for visual QA.

Two modes:
  * train views  -> GT | render pairs, PSNR per view
  * novel orbit  -> evenly spaced azimuths at several elevations, contact sheet

Cameras use the same convention as known_pose_recon.py: world is y-up, the
camera looks at the origin, OpenCV camera axes (x right, y down, z forward).

  python tools/render_splat_gsplat.py --ply /root/.../splat.ply \
      --recon /root/.../recon --views /root/sv3d_p_test/frames \
      --out /root/.../qa --mode all --tile 240
"""
import argparse
import json
import math
import os
from pathlib import Path

import numpy as np
import torch
from PIL import Image, ImageDraw
from gsplat import rasterization


def load_ply(path):
    with open(path, "rb") as fh:
        header = b""
        while True:
            line = fh.readline()
            if not line:
                raise SystemExit("bad ply header")
            header += line
            if line.strip() == b"end_header":
                break
        n = None
        names = []
        for line in header.split(b"\n"):
            parts = line.split()
            if len(parts) >= 3 and parts[0] == b"element" and parts[1] == b"vertex":
                n = int(parts[2])
            if len(parts) >= 3 and parts[0] == b"property" and parts[1] == b"float":
                names.append(parts[2].decode())
        if n is None:
            raise SystemExit("no vertex element")
        arr = np.fromfile(fh, dtype=np.float32, count=n * len(names)).reshape(n, len(names))
    cols = {name: arr[:, i] for i, name in enumerate(names)}
    means = np.stack([cols["x"], cols["y"], cols["z"]], 1).astype(np.float32)
    quats = np.stack([cols[f"rot_{i}"] for i in range(4)], 1).astype(np.float32)
    scales = np.stack([cols[f"scale_{i}"] for i in range(3)], 1).astype(np.float32)
    opac = cols["opacity"].astype(np.float32)
    dc = np.stack([cols[f"f_dc_{i}"] for i in range(3)], 1).astype(np.float32)
    rest = np.stack([cols[f"f_rest_{i}"] for i in range(45)], 1).reshape(n, 3, 15)
    rest = rest.transpose(0, 2, 1)
    sh = np.concatenate([dc[:, None, :], rest], axis=1).astype(np.float32)
    return means, quats, scales, opac, sh


def cam_to_world(elevation_deg, az_deg, radius):
    p = math.radians(90.0 - elevation_deg)
    a = math.radians(az_deg)
    c = radius * np.array([math.sin(p) * math.cos(a), math.cos(p), math.sin(p) * math.sin(a)])
    f = -c / np.linalg.norm(c)
    up = np.array([0.0, 1.0, 0.0])
    right = np.cross(f, up)
    n = np.linalg.norm(right)
    if n < 1e-8:
        right = np.array([1.0, 0.0, 0.0])
    else:
        right /= n
    down = np.cross(f, right)
    T = np.eye(4)
    T[:3, 0], T[:3, 1], T[:3, 2], T[:3, 3] = right, down, f, c
    return T


def render_batch(means, quats, scales, opac, sh, poses, focal, W, H, device, sh_degree=3):
    viewmats = torch.tensor(np.linalg.inv(poses), dtype=torch.float32, device=device)
    Ks = torch.zeros((len(poses), 3, 3), dtype=torch.float32, device=device)
    Ks[:, 0, 0] = focal
    Ks[:, 1, 1] = focal
    Ks[:, 0, 2] = W / 2
    Ks[:, 1, 2] = H / 2
    Ks[:, 2, 2] = 1
    k = (sh_degree + 1) ** 2
    colors, alphas, _ = rasterization(
        means, quats, scales, opac, sh[:, :k],
        viewmats, Ks, W, H, sh_degree=sh_degree, packed=False,
        backgrounds=torch.ones((len(poses), 3), device=device),
        rasterize_mode="antialiased",
    )
    return colors.clamp(0, 1).cpu().numpy(), alphas[..., 0].cpu().numpy()


def to_img(rgb):
    return Image.fromarray((np.clip(rgb, 0, 1) * 255).astype(np.uint8))


def label_tile(img, text, tile, color=(255, 255, 255)):
    canvas = Image.new("RGB", (tile, tile + 18), (16, 16, 16))
    canvas.paste(img.resize((tile, tile), Image.LANCZOS), (0, 18))
    ImageDraw.Draw(canvas).text((4, 3), text, fill=color)
    return canvas


def grid(tiles, cols, path):
    rows = (len(tiles) + cols - 1) // cols
    w, h = tiles[0].size
    sheet = Image.new("RGB", (cols * w, rows * h), (0, 0, 0))
    for i, t in enumerate(tiles):
        sheet.paste(t, ((i % cols) * w, (i // cols) * h))
    sheet.save(path)
    print("wrote", path, sheet.size, flush=True)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--ply", required=True)
    ap.add_argument("--recon", required=True)
    ap.add_argument("--views", default="", help="training view images for the GT compare")
    ap.add_argument("--out", required=True)
    ap.add_argument("--mode", default="all", choices=["train", "orbit", "all"])
    ap.add_argument("--tile", type=int, default=240)
    ap.add_argument("--radius", type=float, default=0.0, help="0 = recon.json radius")
    ap.add_argument("--fov", type=float, default=0.0, help="0 = recon.json fov")
    args = ap.parse_args()

    out = Path(args.out)
    out.mkdir(parents=True, exist_ok=True)
    meta = json.loads((Path(args.recon) / "recon.json").read_text(encoding="utf-8"))
    radius = args.radius or float(meta["radius"])
    fov = args.fov or float(meta["fov"])
    size = int(meta["size"][0])

    cams = np.load(Path(args.recon) / "cameras.npz", allow_pickle=True)
    poses = cams["poses"].astype(np.float64)
    names = [str(n) for n in cams["names"]]
    focal = float(meta["focal"])
    W = H = size

    device = "cuda"
    m, q, s, o, sh = load_ply(args.ply)
    print(f"gaussians {len(m)} ply_scale_p95 {np.percentile(np.exp(s), 95):.4f}", flush=True)
    means = torch.tensor(m, device=device)
    quats = torch.nn.functional.normalize(torch.tensor(q, device=device), dim=-1)
    scales = torch.exp(torch.tensor(s, device=device))
    opac = torch.sigmoid(torch.tensor(o, device=device))
    sh = torch.tensor(sh, device=device)
    print(f"visible (opacity>0.02): {float((opac > 0.02).float().mean()):.3f}", flush=True)

    if args.mode in ("train", "all") and args.views:
        rgb, alpha = render_batch(means, quats, scales, opac, sh, poses, focal, W, H, device)
        tiles = []
        psnrs = []
        for i, name in enumerate(names):
            gt = np.asarray(Image.open(Path(args.views) / name).convert("RGB"), dtype=np.float32) / 255.0
            if gt.shape[0] != H or gt.shape[1] != W:
                gt = np.asarray(Image.fromarray((gt * 255).astype(np.uint8)).resize((W, H)), dtype=np.float32) / 255.0
            mse = float(np.mean((rgb[i] - gt) ** 2))
            ps = 10 * math.log10(1.0 / max(mse, 1e-10))
            psnrs.append(ps)
            to_img(rgb[i]).save(out / f"train_{i:02d}.png")
            tiles.append(label_tile(to_img(gt), f"GT {name} {ps:.2f}dB", args.tile))
            tiles.append(label_tile(to_img(rgb[i]), f"render {i:02d} a={alpha[i].mean():.2f}", args.tile))
        grid(tiles, 2, out / "train_compare.png")
        print(f"trainPsnr mean {np.mean(psnrs):.2f} min {np.min(psnrs):.2f}", flush=True)

    if args.mode in ("orbit", "all"):
        rings = [("e00", 0.0), ("e20", 20.0), ("e40", 40.0), ("e60", 60.0),
                 ("em20", -20.0), ("em40", -40.0)]
        all_tiles = []
        for tag, elev in rings:
            poses_n = np.stack([cam_to_world(elev, a, radius) for a in np.arange(0, 360, 30.0)])
            rgb, _ = render_batch(means, quats, scales, opac, sh, poses_n, focal, W, H, device)
            tiles = []
            for i, a in enumerate(np.arange(0, 360, 30.0)):
                to_img(rgb[i]).save(out / f"orbit_{tag}_{i:02d}.png")
                tiles.append(label_tile(to_img(rgb[i]), f"{tag} az={int(a)}", args.tile))
            grid(tiles, 6, out / f"orbit_{tag}.png")
            all_tiles += tiles
        grid(all_tiles, 6, out / "orbit_all.png")
    print("RENDER_DONE", flush=True)


if __name__ == "__main__":
    main()
