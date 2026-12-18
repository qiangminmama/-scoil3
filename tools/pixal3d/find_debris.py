"""List mesh shells that sit far outside the main body, to catch floating debris.

Usage: python tools/pixal3d/find_debris.py <file.glb> [--x-threshold 0.25]
"""
from __future__ import annotations

import argparse
import sys

import numpy as np
import trimesh


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("glb")
    ap.add_argument("--x-threshold", type=float, default=0.25)
    args = ap.parse_args()

    scene = trimesh.load(args.glb, force="scene")
    mesh = next(g for g in scene.geometry.values() if isinstance(g, trimesh.Trimesh))
    mesh.merge_vertices()

    parts = trimesh.graph.connected_components(mesh.face_adjacency, min_len=1)
    parts.sort(key=len, reverse=True)
    print(f"{args.glb}: {len(parts)} shells, {len(mesh.faces)} faces")

    # core shell = the one holding the torso centre
    rows = []
    for faces in parts:
        pts = mesh.vertices[np.unique(mesh.faces[faces])]
        lo, hi = pts.min(0), pts.max(0)
        size, centre = hi - lo, (lo + hi) / 2
        rows.append((len(faces), size, centre))

    far = [r for r in rows if abs(r[2][0]) > args.x_threshold]
    print(f"shells with |x| > {args.x_threshold}: {len(far)} "
          f"({sum(r[0] for r in far)} faces)")
    for faces, size, centre in sorted(far, key=lambda r: -r[0])[:12]:
        print(f"  faces={faces:>6d} size=({size[0]:.3f},{size[1]:.3f},{size[2]:.3f})"
              f" centre=({centre[0]:+.3f},{centre[1]:+.3f},{centre[2]:+.3f})")

    # symmetry check: does every +x shell have a mirror at -x?
    left = [r for r in far if r[2][0] < 0]
    right = [r for r in far if r[2][0] > 0]
    print(f"left={len(left)} right={len(right)}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
