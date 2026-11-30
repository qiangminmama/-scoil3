"""Evaluate a trained 3DGS PLY on held-out cameras (PSNR / SSIM-ish).

  python tools/eval_holdout.py --ply splat.ply --split /opt/wm/out/ring1-split/holdout \
      --out /opt/wm/out/ring1-eval
"""
import argparse
import json
from pathlib import Path

import numpy as np
import torch
import torch.nn.functional as F
from PIL import Image
from gsplat import rasterization

import importlib.util

HERE = Path(__file__).resolve().parent
_spec = importlib.util.spec_from_file_location("render_turntable", HERE / "render_turntable.py")
rt = importlib.util.module_from_spec(_spec)
_spec.loader.exec_module(rt)


def psnr(a, b):
    mse = float(np.mean((a.astype(np.float64) - b.astype(np.float64)) ** 2))
    return 99.0 if mse <= 1e-9 else float(10 * np.log10((255.0 ** 2) / mse))


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--ply", required=True)
    ap.add_argument("--split", required=True, help="dir with cameras.npz and views/")
    ap.add_argument("--out", required=True)
    args = ap.parse_args()

    device = "cuda"
    means, quats, scales, opacity, sh = rt.load_splat_ply(args.ply)
    cams = np.load(Path(args.split) / "cameras.npz", allow_pickle=True)
    poses = cams["poses"].astype(np.float64)
    names = list(cams["names"])
    focal_y = cams["focal_y"] if "focal_y" in cams.files else cams["focals"]

    params = {
        "means": torch.tensor(means, device=device),
        "quats": F.normalize(torch.tensor(quats, device=device), dim=-1),
        "scales": torch.exp(torch.tensor(scales, device=device)),
        "opac": torch.sigmoid(torch.tensor(torch.tensor(opacity, device=device))),
        "sh": torch.tensor(sh, device=device),
    }
    sh_degree = int(round(sh.shape[1] ** 0.5)) - 1

    out = Path(args.out)
    out.mkdir(parents=True, exist_ok=True)
    results = []
    for i, name in enumerate(names):
        gt_path = Path(args.split) / "views" / name
        gt = np.asarray(Image.open(gt_path).convert("RGB"))
        H, W = gt.shape[:2]
        viewmat = torch.tensor(np.linalg.inv(poses[i]), dtype=torch.float32, device=device)[None]
        K = torch.tensor([[cams["focals"][i], 0, cams["pps"][i][0]],
                          [0, focal_y[i], cams["pps"][i][1]],
                          [0, 0, 1]], dtype=torch.float32, device=device)[None]
        with torch.no_grad():
            rgb, _, _ = rasterization(
                params["means"], params["quats"], params["scales"], params["opac"], params["sh"],
                viewmat, K, W, H, sh_degree=sh_degree, packed=False,
            )
        pred = rgb[0].clamp(0, 1).mul(255).byte().cpu().numpy()
        score = psnr(pred, gt)
        results.append({"view": name, "psnr": round(score, 2)})
        Image.fromarray(pred).save(out / f"pred_{i:02d}.png")
        Image.fromarray(gt).save(out / f"gt_{i:02d}.png")
        print(f"{name}: {score:.2f} dB")

    values = [r["psnr"] for r in results]
    summary = {"views": results, "meanPsnr": round(float(np.mean(values)), 2),
               "minPsnr": round(float(np.min(values)), 2)}
    (out / "eval.json").write_text(json.dumps(summary, indent=2), encoding="utf-8")
    print(json.dumps(summary))
    print("HOLDOUT_DONE")


if __name__ == "__main__":
    main()
