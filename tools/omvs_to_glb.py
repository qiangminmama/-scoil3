"""Pack OpenMVS triangular OBJ, its UVs and original diffuse atlas bytes into GLB."""
import argparse
import hashlib
import json
import math
import os
import struct
import tempfile
from pathlib import Path

import numpy as np


def diffuse_atlases(libraries):
    textures = {}
    for library in libraries:
        material = None
        for line in library.read_text(encoding="utf-8-sig").splitlines():
            fields = line.strip().split(maxsplit=1)
            if len(fields) != 2:
                continue
            key, value = fields
            if key == "newmtl":
                material = value
            elif key.lower() == "map_kd" and material is not None:
                textures[material] = library.parent / value.strip('"')
    return textures


def read_obj(path):
    positions, uvs, normals, libraries = [], [], [], []
    faces = {}
    material = None
    with path.open(encoding="utf-8-sig") as stream:
        for line in stream:
            fields = line.partition("#")[0].strip().split(maxsplit=1)
            if len(fields) != 2:
                continue
            key, data = fields
            if key in ("v", "vt", "vn"):
                values = tuple(map(float, data.split()))
                target, dim = {"v": (positions, 3), "vt": (uvs, 2), "vn": (normals, 3)}[key]
                if len(values) != dim or not all(map(math.isfinite, values)):
                    raise ValueError(f"Invalid OpenMVS {key} record")
                target.append(values)
            elif key == "mtllib":
                libraries.append(path.parent / data.strip('"'))
            elif key == "usemtl":
                material = data
            elif key == "f":
                corners = []
                for token in data.split():
                    indices = token.split("/")
                    if len(indices) not in (2, 3) or not indices[1]:
                        raise ValueError("OpenMVS face lacks UV coordinates")
                    corner = []
                    for index, table in zip(indices, (positions, uvs, normals)):
                        i = int(index)
                        idx = i - 1 if i > 0 else len(table) + i
                        if i == 0 or not 0 <= idx < len(table):
                            raise ValueError("Invalid OBJ face index")
                        corner.append(idx)
                    corners.append(tuple(corner))
                if len(corners) != 3:
                    raise ValueError("Expected OpenMVS triangles")
                faces.setdefault(material, []).append(corners)
    if not faces:
        raise ValueError("OpenMVS OBJ has no faces")
    return positions, uvs, normals, faces, diffuse_atlases(libraries)


def pack(path):
    positions, uvs, normals, groups, atlas_paths = read_obj(path.resolve())
    primitives, views, accessors, materials, textures, images = [], [], [], [], [], []
    binary = bytearray()

    def view(data):
        binary.extend(bytes(-len(binary) % 4))
        views.append({"buffer": 0, "byteOffset": len(binary), "byteLength": len(data)})
        binary.extend(data)
        return len(views) - 1

    def accessor(values, kind, dtype, component, bounds=False):
        array = np.asarray(values, dtype=dtype)
        buffer_view = view(array.tobytes())
        views[buffer_view]["target"] = 34963 if kind == "SCALAR" else 34962
        acc = {"bufferView": buffer_view, "componentType": component,
               "type": kind, "count": len(array)}
        if bounds:
            acc.update(min=array.min(axis=0).tolist(), max=array.max(axis=0).tolist())
        accessors.append(acc)
        return len(accessors) - 1

    atlas_ids, atlas_report = {}, []
    for name, faces in groups.items():
        if name not in atlas_paths:
            raise ValueError(f"Missing diffuse atlas for material {name!r}")
        atlas = atlas_paths[name].resolve()
        if atlas not in atlas_ids:
            data = atlas.read_bytes()
            if data.startswith(b"\x89PNG\r\n\x1a\n"):
                mime = "image/png"
            elif data.startswith(b"\xff\xd8\xff"):
                mime = "image/jpeg"
            else:
                raise ValueError(f"Unsupported OpenMVS atlas: {atlas.name}")
            atlas_ids[atlas] = len(images)
            textures.append({"source": len(images)})
            images.append({"bufferView": view(data), "mimeType": mime})
            atlas_report.append({"file": atlas.name, "bytes": len(data),
                                 "sha256": hashlib.sha256(data).hexdigest()})
        # OBJ indexes position, texture and normal independently. Split only
        # where corners differ so UV seams and hard normals survive.
        corners = {}
        indices = []
        for face in faces:
            for corner in face:
                position = positions[corner[0]]
                uv = uvs[corner[1]]
                normal = normals[corner[2]] if len(corner) == 3 else None
                key = (position, uv, normal)
                indices.append(corners.setdefault(key, len(corners)))
        attrs = {"POSITION": accessor([position for position, _, _ in corners], "VEC3", "<f4", 5126, True),
                 "TEXCOORD_0": accessor([(u, 1 - v) for _, (u, v), _ in corners],
                                        "VEC2", "<f4", 5126)}
        if any(normal is not None for _, _, normal in corners):
            if not all(normal is not None for _, _, normal in corners):
                raise ValueError("Mixed normal indexing in one material")
            attrs["NORMAL"] = accessor([normal for _, _, normal in corners], "VEC3", "<f4", 5126)
        primitives.append({"attributes": attrs, "indices": accessor(indices, "SCALAR", "<u4", 5125),
                           "material": len(materials)})
        materials.append({"name": name, "pbrMetallicRoughness": {
            "metallicFactor": 0, "roughnessFactor": 1, "baseColorTexture": {"index": atlas_ids[atlas]}}})

    doc = {"asset": {"version": "2.0"}, "scene": 0, "scenes": [{"nodes": [0]}],
           "nodes": [{"mesh": 0}], "meshes": [{"primitives": primitives}], "materials": materials,
           "textures": textures, "images": images, "bufferViews": views, "accessors": accessors,
           "buffers": [{"byteLength": len(binary)}]}
    encoded = json.dumps(doc, separators=(",", ":")).encode()
    encoded += b" " * (-len(encoded) % 4)
    binary.extend(bytes(-len(binary) % 4))
    raw = struct.pack("<4sIIII", b"glTF", 2, 28 + len(encoded) + len(binary), len(encoded), 0x4E4F534A)
    raw += encoded + struct.pack("<II", len(binary), 0x004E4942) + binary
    points = np.asarray(positions)
    lo, hi = points.min(axis=0), points.max(axis=0)
    centre = (lo + hi) / 2
    direction = np.array([0.2, 0.3, 1.0])
    eye = centre + direction / np.linalg.norm(direction) * np.linalg.norm(hi - centre) * 1.8
    info = {"verts": sum(accessors[p["attributes"]["POSITION"]]["count"] for p in primitives),
            "faces": sum(map(len, groups.values())), "glbMB": round(len(raw)/1e6, 2),
            "camera": eye.tolist(), "target": centre.tolist(), "textured": True,
            "atlases": atlas_report, "glbSha256": hashlib.sha256(raw).hexdigest()}
    return raw, info


def publish(path, data):
    with tempfile.NamedTemporaryFile(dir=path.parent, delete=False) as stream:
        temp = Path(stream.name)
    try:
        temp.write_bytes(data)
        os.replace(temp, path)
    finally:
        temp.unlink(missing_ok=True)


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--obj", type=Path, required=True)
    parser.add_argument("--out", type=Path, required=True)
    parser.add_argument("--max-faces", type=int, help="legacy option; full mesh is always preserved")
    args = parser.parse_args()
    raw, info = pack(args.obj)
    args.out.mkdir(parents=True, exist_ok=True)
    publish(args.out / "mesh.glb", raw)
    publish(args.out / "mesh.json", json.dumps(info, indent=2).encode())
    print("OMVS_GLB_DONE", json.dumps(info))


if __name__ == "__main__":
    main()
