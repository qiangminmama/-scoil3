"""Render a turntable from a trained 3DGS PLY (INRIA layout).

  python tools/render_turntable.py --ply /opt/wm/out/wt/.../splat.ply \
      --recon /opt/wm/out/wt/.../recon --out frames_dir --frames 24 --size 512

The camera ring is derived from the training cameras in cameras.npz: same centre,
same radius, elevation from the training set.  Output frames can be assembled into
a GIF/MP4 by the caller.
"""
import argparse
import json
from pathlib import Path

import numpy as np
import torch
import torch.nn.functional as F

try:
    from gsplat import rasterization
except ImportError as exc:  # pragma: no cover
    raise SystemExit(f"gsplat is required: {exc}")

PLY_DTYPES = {"char": "i1", "uchar": "u1", "short": "i2", "ushort": "u2",
              "int": "i4", "uint": "u4", "float": "f4", "double": "f8"}
PLY_SIZES = {"char": 1, "uchar": 1, "short": 2, "ushort": 2,
             "int": 4, "uint": 4, "float": 4, "double": 8}


def load_splat_ply(path: str):
    with open(path, "rb") as fh:
        header = []
        while True:
            line = fh.readline()
            if not line:
                raise SystemExit("unexpected EOF in PLY header")
            text = line.decode("ascii", "replace").strip()
            header.append(text)
            if text == "end_header":
                break
        body = fh.read()

    count, props = 0, []
    for line in header:
        parts = line.split()
        if not parts:
            continue
        if parts[0] == "element" and len(parts) > 2 and parts[1] == "vertex":
            count = int(parts[2])
        elif parts[0] == "property" and len(parts) >= 3 and parts[1] != "list":
            props.append((parts[2], parts[1]))

    dtype = np.dtype([(name, "<" + PLY_DTYPES[t]) for name, t in props])
    arr = np.frombuffer(body, dtype=dtype, count=count)

    means = np.stack([arr["x"], arr["y"], arr["z"]], 1).astype(np.float32)
    scales = np.stack([arr[f"scale_{i}"] for i in range(3)], 1).astype(np.float32)
    quats = np.stack([arr[f"rot_{i}"] for i in range(4)], 1).astype(np.float32)
    opacity = arr["opacity"].astype(np.float32)
    dc = np.stack([arr[f"f_dc_{i}"] for i in range(3)], 1).astype(np.float32)[:, None, :]

    rest_names = sorted(
        [n for n, _ in props if n.startswith("f_rest_")],
        key=lambda n: int(n.split("_")[-1]),
    )
    if rest_names:
        rest = np.stack([arr[n] for n in rest_names], 1).astype(np.float32)  # (N, 3*(K-1))
        k1 = rest.shape[1] // 3
        rest = rest.reshape(len(arr), 3, k1).transpose(0, 2, 1)              # (N, K-1, 3)
        sh = np.concatenate([dc, rest], axis=1)
    else:
        sh = dc
    return means, quats, scales, opacity, sh


def look_at(eye, centre, up=np.array([0.0, 1.0, 0.0])):
    f = centre - eye
    f = f / max(np.linalg.norm(f), 1e-8)
    right = np.cross(f, up)
    right = right / max(np.linalg.norm(right), 1e-8)
    true_up = np.cross(right, f)
    m = np.eye(4)
    m[:3, 0] = right
    m[:3, 1] = true_up
    m[:3, 2] = f          # OpenCV convention: camera looks down +z
    m[:3, 3] = eye
    return m


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--ply", required=True)
    ap.add_argument("--recon", required=True, help="directory holding cameras.npz")
    ap.add_argument("--out", required=True)
    ap.add_argument("--frames", type=int, default=24)
    ap.add_argument("--size", type=int, default=512)
    ap.add_argument("--elev", type=float, default=12.0, help="orbit elevation in degrees")
    ap.add_argument("--radius-scale", type=float, default=1.0)
    ap.add_argument("--train-view", type=int, default=-1,
                    help="also render this training camera index (for GT comparison)")
    args = ap.parse_args()

    out = Path(args.out)
    out.mkdir(parents=True, exist_ok=True)
    device = "cuda"

    means, quats, scales, opacity, sh = load_splat_ply(args.ply)
    cams = np.load(Path(args.recon) / "cameras.npz", allow_pickle=True)
    poses = cams["poses"].astype(np.float64)   # c2w
    centres = poses[:, :3, 3]
    centre = means.mean(0).astype(np.float64)
    # frame the *object*, not the cameras: use the gaussian extent
    radii = np.linalg.norm(means - centre, axis=1)
    obj_radius = float(np.percentile(radii, 95))
    radius = float(np.median(np.linalg.norm(centres - centre, axis=1))) * args.radius_scale

    params = {
        "means": torch.tensor(means, device=device),
        "quats": F.normalize(torch.tensor(quats, device=device), dim=-1),
        "scales": torch.exp(torch.tensor(scales, device=device)),
        "opac": torch.sigmoid(torch.tensor(opacity, device=device)),
        "sh": torch.tensor(sh, device=device),
    }
    sh_degree = int(round(sh.shape[1] ** 0.5)) - 1

    H = W = args.size
    focal = 0.9 * W
    K = torch.tensor([[focal, 0, W / 2], [0, focal, H / 2], [0, 0, 1]], device=device)[None]
    elev = np.deg2rad(args.elev)

    # pull the camera in so the object fills the frame
    half_fov = np.arctan(W / (2 * focal))
    orbit_dist = float(obj_radius / np.tan(half_fov) * 1.15)

    if args.train_view >= 0:
        from PIL import Image
        v = args.train_view
        viewmat = torch.tensor(np.linalg.inv(poses[v]), dtype=torch.float32, device=device)[None]
        f_train = float(cams["focals"][v])
        pp = cams["pps"][v]
        hh, ww = int(cams["sizes"][v][0]), int(cams["sizes"][v][1])
        Kt = torch.tensor([[f_train, 0, float(pp[0])], [0, f_train, float(pp[1])], [0, 0, 1]],
                          device=device)[None]
        with torch.no_grad():
            rgb, _, _ = rasterization(
                params["means"], params["quats"], params["scales"], params["opac"], params["sh"],
                viewmat, Kt, ww, hh, sh_degree=sh_degree, packed=False,
            )
        img = rgb[0].clamp(0, 1).mul(255).byte().cpu().numpy()
        Image.fromarray(img).save(out / f"train_view_{v:02d}.png")
        print(f"train view {v} rendered ({ww}x{hh}, focal {f_train:.1f})")

    saved = []
    for i in range(args.frames):
        az = 2 * np.pi * i / args.frames
        eye = centre + orbit_dist * np.array([np.cos(az) * np.cos(elev), np.sin(elev), np.sin(az) * np.cos(elev)])
        c2w = look_at(eye, centre)
        viewmat = torch.tensor(np.linalg.inv(c2w), dtype=torch.float32, device=device)[None]
        with torch.no_grad():
            rgb, _, _ = rasterization(
                params["means"], params["quats"], params["scales"], params["opac"], params["sh"],
                viewmat, K, W, H, sh_degree=sh_degree, packed=False,
            )
        img = rgb[0].clamp(0, 1).mul(255).byte().cpu().numpy()
        from PIL import Image
        p = out / f"tt_{i:03d}.png"
        Image.fromarray(img).save(p)
        saved.append(p.name)

    meta = {"frames": saved, "size": args.size, "shDegree": sh_degree,
            "gaussians": int(len(means)), "centre": centre.round(3).tolist(),
            "radius": round(radius, 4)}
    (out / "turntable.json").write_text(json.dumps(meta, indent=2), encoding="utf-8")
    print(json.dumps(meta))
    print("TURNTABLE_DONE")


if __name__ == "__main__":
    main()
