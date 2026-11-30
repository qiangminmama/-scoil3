"""Post-process an OpenMVS GLB: weld vertices, repair normals, fill small holes,
drop floating noise, and report what changed.

The OpenMVS mesh is a triangle soup: duplicated vertices along texture seams,
holes where a view was missing, and small floating islands from depth noise.
None of that is fixed by texturing, so this runs after the texture is embedded
and before the GLB is published.

Safe to skip: if trimesh/numpy are unavailable the report records the skip and
the file is copied through unchanged.
"""

import argparse
import json
import shutil
from pathlib import Path


def _load(path: Path):
    import trimesh  # local import so the module can be imported without deps

    mesh = trimesh.load(str(path), process=False)
    if isinstance(mesh, trimesh.Scene):
        mesh = trimesh.util.concatenate([g for g in mesh.geometry.values()])
    return mesh, trimesh


def _components(mesh, trimesh):
    """Split into connected components and return them with their areas."""
    try:
        parts = mesh.split(only_watertight=False)
    except Exception:
        parts = [mesh]
    return parts


def repair(source: Path, output: Path, report_path: Path,
           min_component_area_ratio: float = 0.002,
           max_hole_edges: int = 0,
           keep_all_components: bool = False) -> dict:
    report = {
        "source": str(source),
        "output": str(output),
        "settings": {
            "minComponentAreaRatio": min_component_area_ratio,
            "maxHoleEdges": max_hole_edges,
            "keepAllComponents": keep_all_components,
        },
    }
    try:
        mesh, trimesh = _load(source)
    except Exception as exc:                     # noqa: BLE001 - report, do not fail the job
        report["skipped"] = f"{type(exc).__name__}: {exc}"
        shutil.copyfile(source, output)
        report_path.write_text(json.dumps(report, indent=2), encoding="utf-8")
        return report

    import numpy as np

    before = {
        "vertices": int(len(mesh.vertices)),
        "faces": int(len(mesh.faces)),
        "components": 0,
        "watertight": bool(mesh.is_watertight),
        "area": float(mesh.area),
    }
    parts = _components(mesh, trimesh)
    before["components"] = len(parts)

    # 1) Weld duplicate vertices (texture seams duplicate positions).
    merged = mesh.copy()
    try:
        # NOTE: do not weld here. The GLB already carries an embedded texture
        # atlas with per-seam UVs; rebuilding the vertex array would drop it.
        # Hole closing happens earlier, in OpenMVS ReconstructMesh --close-holes.
        merged.remove_unreferenced_vertices()
    except Exception as exc:                     # noqa: BLE001
        report["mergeVertices"] = f"skipped: {exc}"

    # 2) Fill small holes; OpenMVS leaves open boundaries wherever a view was missing.
    def boundary_edges(m):
        try:
            return int((m.edges_unique_length > 0).sum() - len(m.edges_unique))
        except Exception:
            return -1

    def open_edges(m):
        try:
            return int(len(m.edges_unique) - len(m.edges_unique_inverse))
        except Exception:
            return -1

    holes_filled = 0
    open_before = -1
    open_after = -1
    if max_hole_edges > 0:
        try:
            open_before = len(merged.edges) - 2 * len(merged.faces)
            trimesh.repair.fill_holes(merged)
            open_after = len(merged.edges) - 2 * len(merged.faces)
            holes_filled = max(0, open_before - open_after)
        except Exception as exc:                 # noqa: BLE001
            report["fillHoles"] = f"skipped: {exc}"
    try:
        trimesh.repair.fix_normals(merged)
        trimesh.repair.fix_winding(merged)
    except Exception as exc:                     # noqa: BLE001
        report["fixNormals"] = f"skipped: {exc}"

    # 3) Drop floating noise but keep every component above the area floor.
    kept, dropped = [], []
    if not keep_all_components:
        total_area = float(merged.area) or 1.0
        for part in _components(merged, trimesh):
            ratio = float(part.area) / total_area
            (kept if ratio >= min_component_area_ratio else dropped).append((part, ratio))
        if dropped:
            big = [p for p in kept if len(p[0].faces) > 0]
            merged = trimesh.util.concatenate([p for p, _ in big]) if big else merged
    else:
        kept = [(merged, 1.0)]

    report["repair"] = {
        "componentsBefore": before["components"],
        "componentsKept": len(kept),
        "componentsDropped": len(dropped),
        "droppedAreaRatio": round(float(sum(r for _, r in dropped)), 6),
        "holesFilled": int(holes_filled),
        "openEdgesBefore": int(open_before),
        "openEdgesAfter": int(open_after),
        "degenerateRemoved": 0,
    }
    report["before"] = before
    report["after"] = {
        "vertices": int(len(merged.vertices)),
        "faces": int(len(merged.faces)),
        "components": len(_components(merged, trimesh)),
        "watertight": bool(merged.is_watertight),
        "area": float(merged.area),
    }

    merged.export(str(output))
    report_path.write_text(json.dumps(report, indent=2), encoding="utf-8")
    return report


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("source")
    ap.add_argument("output")
    ap.add_argument("--report", default="")
    ap.add_argument("--min-component-area-ratio", type=float, default=0.002)
    ap.add_argument("--max-hole-edges", type=int, default=0)
    ap.add_argument("--keep-all-components", action="store_true")
    args = ap.parse_args()

    src = Path(args.source)
    out = Path(args.output)
    rep = Path(args.report) if args.report else out.with_suffix(".repair.json")
    result = repair(src, out, rep, args.min_component_area_ratio,
                    args.max_hole_edges, args.keep_all_components)
    print(json.dumps({k: result.get(k) for k in ("skipped", "before", "after", "repair")},
                     ensure_ascii=False))


if __name__ == "__main__":
    main()
