"""Backfill per-frame angles into a sampler metrics.json that predates the change.

Only possible when the file records enough to reproduce the sampler's own formula
(elevation + azOffset).  The result is written back with a `derivedFrom` note so
nobody mistakes it for a recorded value.
"""
import argparse
import json
from pathlib import Path

import numpy as np


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--metrics", required=True)
    args = ap.parse_args()

    path = Path(args.metrics)
    meta = json.loads(path.read_text(encoding="utf-8"))
    if meta.get("azimuthsDeg"):
        print("already has azimuthsDeg:", len(meta["azimuthsDeg"]))
        return

    frames = int(meta["frames"])
    elevation = float(meta.get("elevation", 0.0))
    az_offset = float(meta.get("azOffset", 0.0))

    polars = np.deg2rad(np.full(frames, 90.0 - elevation))
    az = np.deg2rad((np.linspace(0, 360, frames + 1)[1:] + az_offset) % 360)
    az = np.mod(az - az[-1], 2 * np.pi)
    az[:-1].sort()

    meta["polarsDeg"] = [round(float(np.rad2deg(p)), 4) for p in polars]
    meta["azimuthsDeg"] = [round(float(np.rad2deg(a)) % 360.0, 4) for a in az]
    meta["azOffset"] = az_offset
    meta["derivedFrom"] = "recomputed from recorded elevation/azOffset (pre-recording run)"
    path.write_text(json.dumps(meta, indent=2), encoding="utf-8")

    print(f"frames={frames} elevation={elevation} azOffset={az_offset}")
    print("azimuthsDeg:", meta["azimuthsDeg"][:5], "...", meta["azimuthsDeg"][-3:])
    print("BACKFILL_DONE")


if __name__ == "__main__":
    main()
