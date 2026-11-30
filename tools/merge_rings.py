"""Merge several SV3D-p rings (each a full 360 deg orbit at one elevation) into
one multi-elevation frame set with exact per-frame camera angles.

  python tools/merge_rings.py --ring 0=C:/AI/tmp/sv3d_p_obj \
      --ring 30=C:/AI/tmp/sv3d_p_e30 --ring -30=C:/AI/tmp/sv3d_p_em30 \
      --out C:/AI/tmp/sv3d_multi
"""
import argparse
import json
import shutil
from pathlib import Path

import numpy as np


def ring_angles(frames, elevation, metrics_path):
    p = Path(metrics_path)
    if p.is_file():
        m = json.loads(p.read_text(encoding="utf-8"))
        az = m.get("azimuthsDeg")
        pol = m.get("polarsDeg")
        if az and pol and len(az) == frames and len(pol) == frames:
            return [float(v) for v in pol], [float(v) % 360.0 for v in az]
    polar = np.full(frames, 90.0 - elevation)
    az = (np.linspace(0, 360, frames + 1)[1:] % 360.0)
    az = np.mod(az - az[-1], 360.0)
    az[:-1].sort()
    return polar.tolist(), az.tolist()


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--ring", action="append", required=True,
                    help="elevation=dir, e.g. 30=C:/AI/tmp/sv3d_p_e30")
    ap.add_argument("--keep", action="append", default=[],
                    help="elevation=0-4,10-13,18-20 ; only copy these frame indices of that ring")
    ap.add_argument("--out", required=True)
    args = ap.parse_args()

    keep = {}
    for spec in args.keep:
        elev_s, idx_s = spec.split("=", 1)
        idx = set()
        for part in idx_s.split(","):
            part = part.strip()
            if not part:
                continue
            if "-" in part:
                a, b = part.split("-", 1)
                idx.update(range(int(a), int(b) + 1))
            else:
                idx.add(int(part))
        keep[float(elev_s)] = idx

    out = Path(args.out)
    out.mkdir(parents=True, exist_ok=True)
    polars, azimuths, entries = [], [], []
    idx = 0
    for spec in args.ring:
        if "=" not in spec:
            raise SystemExit(f"bad --ring {spec}, expected elevation=dir")
        elev_s, dir_s = spec.split("=", 1)
        elev = float(elev_s)
        src = Path(dir_s)
        names = sorted(p.name for p in src.glob("frame_*.png") if p.name[6:8].isdigit())
        if not names:
            raise SystemExit(f"no frames in {src}")
        pol, az = ring_angles(len(names), elev, src / "metrics.json")
        sel = keep.get(elev)
        if sel is not None:
            pairs = [(n, p, a) for i, (n, p, a) in enumerate(zip(names, pol, az)) if i in sel]
            print(f"ring elev {elev:+.0f}: keeping {len(pairs)}/{len(names)} frames")
        else:
            pairs = list(zip(names, pol, az))
        for name, p, a in pairs:
            dst = out / f"frame_{idx:02d}.png"
            shutil.copyfile(src / name, dst)
            polars.append(round(p, 4))
            azimuths.append(round(a, 4))
            idx += 1
        entries.append({"elevation": elev, "dir": str(src), "frames": len(pairs)})
        print(f"ring elev {elev:+.0f}: {len(names)} frames -> {idx - len(names)}..{idx - 1}")

    meta = {
        "model": "sv3d_p", "frames": idx, "rings": entries,
        "polarsDeg": polars, "azimuthsDeg": azimuths,
        "frameOrder": [f"frame_{i:02d}.png" for i in range(idx)],
    }
    (out / "metrics.json").write_text(json.dumps(meta, indent=2), encoding="utf-8")
    print(f"MERGED_DONE {idx} frames -> {out}")


if __name__ == "__main__":
    main()
