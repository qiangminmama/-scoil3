"""Inspect exported triangle geometry and embedded textures without altering it."""

import argparse
import json
import struct
from pathlib import Path

import numpy as np
import trimesh
from PIL import Image


def inspect(path):
    Image.MAX_IMAGE_PIXELS = None
    with path.open("rb") as handle:
        magic, version, size = struct.unpack("<4sII", handle.read(12))
        if magic != b"glTF" or version != 2 or size != path.stat().st_size:
            raise ValueError("Invalid GLB header or truncated file")
        length, kind = struct.unpack("<II", handle.read(8))
        if kind != 0x4E4F534A:
            raise ValueError("Missing glTF JSON chunk")
        gltf = json.loads(handle.read(length))
    scene = trimesh.load(
        str(path), force="scene", process=False,
    )
    geometries = list(scene.geometry.values())
    triangles = sum(len(mesh.faces) for mesh in geometries)
    finite = all(np.isfinite(mesh.vertices).all() for mesh in geometries)
    degenerate = sum(int((mesh.area_faces <= 1e-12).sum()) for mesh in geometries)
    textured = sum(
        len(mesh.faces) for mesh in geometries
        if getattr(mesh.visual, "uv", None) is not None
    )
    images = gltf.get("images", [])
    issues = []
    if not triangles or not finite:
        issues.append("invalid_geometry")
    if not images or textured != triangles:
        issues.append("missing_texture_or_uv")
    if degenerate:
        issues.append("degenerate_triangles")
    return {
        "schemaVersion": 1, "triangles": triangles,
        "vertices": sum(len(mesh.vertices) for mesh in geometries),
        "geometryCount": len(geometries), "finiteVertices": bool(finite),
        "degenerateTriangles": degenerate, "uvTriangles": textured,
        "textureCount": len(images),
        "embeddedTextures": sum("bufferView" in image for image in images),
        "bounds": scene.bounds.tolist() if geometries else None,
        "fileBytes": path.stat().st_size, "issues": issues,
        "qualityStatus": "needs_review",
        "ueValidated": False,
        "limitations": ["Scale and orientation require calibration",
                        "Visual completeness requires source-image comparison",
                        "Collision and LODs have not been generated"],
    }


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("mesh", type=Path)
    parser.add_argument("output", type=Path)
    args = parser.parse_args()
    report = inspect(args.mesh)
    args.output.write_text(json.dumps(report, indent=2), encoding="utf-8")
    print(json.dumps(report))
