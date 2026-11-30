"""Remove disconnected background geometry while preserving texture coordinates."""

import argparse
import json
from pathlib import Path

import trimesh
from PIL import Image

Image.MAX_IMAGE_PIXELS = None


def filter_components(source: Path, output: Path, report_path: Path) -> dict:
    loaded = trimesh.load(str(source), force="scene", process=False)
    meshes = []
    for geometry in loaded.geometry.values():
        meshes.extend(geometry.split(only_watertight=False))
    if not meshes:
        raise ValueError("No mesh components found")

    meshes.sort(key=lambda mesh: len(mesh.faces), reverse=True)
    total_faces = sum(len(mesh.faces) for mesh in meshes)
    primary = meshes[0]
    primary_faces = len(primary.faces)
    primary_ratio = primary_faces / total_faces
    removed_faces = total_faces - primary_faces

    # A dominant component is a reliable automatic subject signal. Ambiguous
    # scenes require an explicit ROI instead of silently discarding geometry.
    if len(meshes) > 1 and primary_ratio < 0.70:
        raise ValueError(
            f"Ambiguous subject: largest component contains only {primary_ratio:.1%} of faces"
        )

    output.write_bytes(trimesh.exchange.gltf.export_glb(primary))
    report = {
        "componentCountBefore": len(meshes),
        "componentCountAfter": 1,
        "facesBefore": total_faces,
        "facesAfter": primary_faces,
        "removedFaces": removed_faces,
        "removedFaceRatio": removed_faces / total_faces,
        "primaryFaceRatio": primary_ratio,
        "primaryBounds": primary.bounds.tolist(),
        "rule": "dominant_largest_connected_component",
    }
    report_path.write_text(json.dumps(report, indent=2), encoding="utf-8")
    return report


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("source", type=Path)
    parser.add_argument("output", type=Path)
    parser.add_argument("report", type=Path)
    args = parser.parse_args()
    print(json.dumps(filter_components(args.source, args.output, args.report)))
