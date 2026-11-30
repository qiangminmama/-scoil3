"""Fetch SRTM 1 arc-second tiles and cut a bbox out of them.

Source: AWS Open Data `elevation-tiles-prod/skadi` (public SRTM-derived tiles, no
API key, no rate limit).  Each tile is a gzipped 3601x3601 int16 grid covering one
degree, north-up, big-endian, voids = -32768.

Output .npz holds a north-up height grid plus its georeference, which is what
tools/scenic_world.py samples.

  python tools/dem_srtm.py --bbox 30.232 120.128 30.268 120.163 --out out/dem/westlake.npz
"""
import argparse
import gzip
import io
import math
import urllib.request
from pathlib import Path

import numpy as np

BASE = "https://s3.amazonaws.com/elevation-tiles-prod/skadi"
CACHE = Path(r"C:\AI\tmp\dem")
SIZE = 3601


def tile_name(lat, lon):
    ns = "N" if lat >= 0 else "S"
    ew = "E" if lon >= 0 else "W"
    return f"{ns}{abs(lat):02d}{ew}{abs(lon):03d}"


def fetch(lat, lon):
    CACHE.mkdir(parents=True, exist_ok=True)
    name = tile_name(lat, lon)
    path = CACHE / f"{name}.hgt"
    if path.exists() and path.stat().st_size == SIZE * SIZE * 2:
        return path
    url = f"{BASE}/{name[:3]}/{name}.hgt.gz"
    print("fetch", url, flush=True)
    with urllib.request.urlopen(url, timeout=120) as r:
        raw = gzip.decompress(r.read())
    if len(raw) != SIZE * SIZE * 2:
        raise SystemExit(f"{name}: got {len(raw)} bytes, expected {SIZE*SIZE*2}")
    path.write_bytes(raw)
    return path


def load_tile(lat, lon):
    path = fetch(lat, lon)
    arr = np.frombuffer(path.read_bytes(), dtype=">i2").reshape(SIZE, SIZE).astype(np.float64)
    arr[arr == -32768] = np.nan
    return arr


def sample_tiles(bbox, nx, nz):
    s, w, n, e = bbox
    lats = np.linspace(n, s, nz)
    lons = np.linspace(w, e, nx)
    out = np.full((nz, nx), np.nan)
    tiles = {}
    for j, lat in enumerate(lats):
        for i, lon in enumerate(lons):
            key = (math.floor(lat), math.floor(lon))
            if key not in tiles:
                tiles[key] = load_tile(*key)
            arr = tiles[key]
            fy = (key[0] + 1 - lat) * (SIZE - 1)
            fx = (lon - key[1]) * (SIZE - 1)
            y0 = int(np.clip(fy, 0, SIZE - 2))
            x0 = int(np.clip(fx, 0, SIZE - 2))
            ty, tx = fy - y0, fx - x0
            v = (arr[y0, x0] * (1 - ty) * (1 - tx) + arr[y0 + 1, x0] * ty * (1 - tx)
                 + arr[y0, x0 + 1] * (1 - ty) * tx + arr[y0 + 1, x0 + 1] * ty * tx)
            out[j, i] = v
    return out


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--bbox", nargs=4, type=float, required=True, metavar=("S", "W", "N", "E"))
    ap.add_argument("--out", required=True)
    ap.add_argument("--size", type=int, default=256, help="grid size on the long side")
    args = ap.parse_args()

    s, w, n, e = args.bbox
    span_x = (e - w) * math.cos(math.radians((s + n) / 2))
    span_y = (n - s)
    if span_x >= span_y:
        nx = args.size
        nz = max(8, int(round(args.size * span_y / span_x)))
    else:
        nz = args.size
        nx = max(8, int(round(args.size * span_x / span_y)))

    heights = sample_tiles(args.bbox, nx, nz)
    nan = int(np.isnan(heights).sum())
    if nan:
        heights = np.where(np.isnan(heights), np.nanmedian(heights), heights)

    out = Path(args.out)
    out.parent.mkdir(parents=True, exist_ok=True)
    np.savez_compressed(out,
                        heights=heights.astype(np.float32),
                        lat0=float(n), lon0=float(w),
                        dlat=float((s - n) / (nz - 1)), dlon=float((e - w) / (nx - 1)))
    print(f"grid {nz}x{nx}  min {heights.min():.1f} m  max {heights.max():.1f} m  voids {nan}")
    print("DEM_DONE", out)


if __name__ == "__main__":
    main()
