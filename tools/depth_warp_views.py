"""Depth-consistent novel views from one hero image.

Generated multi-view models (SV3D, Zero123++) invent each view independently,
so neighbouring views disagree about geometry.  This script takes a single
source image plus its depth map and camera poses, and forward-warps the pixels
into every target view with a z-buffer.  All views then share ONE geometry, so
cross-view consistency holds by construction.

Limits (read before trusting the output):
  * Only surfaces visible in the hero image can be warped.  Large baselines
    expose holes; they are written to the mask, not hidden.
  * Depth is relative unless the depth model is metric.  Poses are in the
    same unit as depth.
  * Holes are optionally filled by a separate inpainting stage (not here).
    Inpainted pixels are hallucinated and must be excluded from any
    geometry-based evidence.

Inputs
  --image   RGB hero image (PNG/JPG)
  --depth   depth map (.npy float32, HxW, same size as image, larger = farther)
  --poses   JSON: {"fx":..,"fy":..,"cx":..,"cy":..,"views":[{"name":..,"R":[[3x3]],"t":[3]}]}
            R, t map source-camera coordinates into the target camera:
            X_tgt = R @ X_src + t.  The source view must be the identity pose.
  --out     output directory

Outputs
  <out>/<name>.png       warped colour (holes black)
  <out>/<name>_mask.png  255 where the pixel was observed, 0 for holes
  <out>/report.json      per-view coverage numbers
"""
import argparse
import json
from pathlib import Path

import numpy as np
from PIL import Image


def depth_edge_mask(depth, edge_tau=0.1, min_depth=1e-3):
    """True where the relative depth gradient exceeds edge_tau.

    Pixels on a depth discontinuity smear foreground colour over the background
    when splatted.  Marking them unusable turns them into holes for the
    inpainting stage instead of stretched colour.
    """
    z = depth.astype(np.float64)
    # Non-finite depths (sky / unrendered background) must not poison the
    # gradient; treat them as far away, which keeps real silhouettes as edges.
    z = np.where(np.isfinite(z) & (z > 0), z, 1e4)
    gy, gx = np.gradient(z)
    rel = np.maximum(np.abs(gx), np.abs(gy)) / np.maximum(z, min_depth)
    return rel > edge_tau


def warp_view(img, depth, K, R, t, min_depth=1e-3, edge_tau=0.1):
    h, w = depth.shape
    fx, fy, cx, cy = K
    vv, uu = np.mgrid[0:h, 0:w]
    z = depth.astype(np.float64)
    edge = depth_edge_mask(depth, edge_tau, min_depth)
    finite = np.isfinite(z) & (z > min_depth)
    valid = finite & ~edge
    zs_src = np.where(finite, z, 0.0)  # keep invalid pixels finite
    x = (uu - cx) / fx * zs_src
    y = (vv - cy) / fy * zs_src
    P = np.stack([x, y, zs_src], axis=-1).reshape(-1, 3)
    Q = P @ R.T + t
    zt = Q[:, 2]
    ok = valid.reshape(-1) & (zt > min_depth)
    zs = np.where(ok, zt, 1.0)
    ut = np.zeros(len(zt), dtype=np.int64)
    vt = np.zeros(len(zt), dtype=np.int64)
    ut[ok] = np.round(fx * Q[ok, 0] / zs[ok] + cx).astype(np.int64)
    vt[ok] = np.round(fy * Q[ok, 1] / zs[ok] + cy).astype(np.int64)
    inside = ok & (ut >= 0) & (ut < w) & (vt >= 0) & (vt < h)
    src = np.flatnonzero(inside)
    dst = vt[src] * w + ut[src]
    zbuf = np.full(h * w, np.inf)
    np.minimum.at(zbuf, dst, zt[src])
    keep = src[zt[src] == zbuf[dst]]
    out = np.zeros((h * w, 3), dtype=np.uint8)
    mask = np.zeros(h * w, dtype=bool)
    flat_img = img.reshape(-1, 3)
    out[dst[zt[src] == zbuf[dst]]] = flat_img[keep]
    mask[dst[zt[src] == zbuf[dst]]] = True
    return out.reshape(h, w, 3), mask.reshape(h, w)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--image", required=True)
    ap.add_argument("--depth", required=True)
    ap.add_argument("--poses", required=True)
    ap.add_argument("--out", required=True)
    ap.add_argument("--max-hole", type=float, default=0.6,
                    help="views with a larger hole fraction are flagged, not dropped")
    ap.add_argument("--edge-tau", type=float, default=0.1,
                    help="relative depth gradient above which pixels are culled")
    args = ap.parse_args()

    img = np.asarray(Image.open(args.image).convert("RGB"))
    depth = np.load(args.depth).astype(np.float32)
    if depth.shape != img.shape[:2]:
        raise SystemExit(f"depth {depth.shape} != image {img.shape[:2]}")
    spec = json.loads(Path(args.poses).read_text(encoding="utf-8"))
    K = (float(spec["fx"]), float(spec["fy"]), float(spec["cx"]), float(spec["cy"]))

    edge_frac = float(depth_edge_mask(depth, args.edge_tau).mean())
    out = Path(args.out)
    out.mkdir(parents=True, exist_ok=True)
    report = []
    for v in spec["views"]:
        R = np.asarray(v["R"], dtype=np.float64)
        t = np.asarray(v["t"], dtype=np.float64)
        colour, mask = warp_view(img, depth, K, R, t, edge_tau=args.edge_tau)
        hole = 1.0 - float(mask.mean())
        Image.fromarray(colour).save(out / f"{v['name']}.png")
        Image.fromarray((mask * 255).astype(np.uint8)).save(out / f"{v['name']}_mask.png")
        report.append({"name": v["name"], "observed": round(1 - hole, 4),
                       "hole": round(hole, 4), "flagged": hole > args.max_hole})
        print(v["name"], "observed %.3f" % (1 - hole), flush=True)
    (out / "report.json").write_text(json.dumps({
        "edge_tau": args.edge_tau,
        "source_edge_fraction": round(edge_frac, 4),
        "views": report,
    }, indent=2), encoding="utf-8")
    print("DEPTH_WARP_DONE", len(report), "views")


if __name__ == "__main__":
    main()
