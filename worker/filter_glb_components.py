"""Filter disconnected GLB triangles without decoding its embedded texture."""

import argparse
import json
import struct
from pathlib import Path


def read_glb(path):
    raw = path.read_bytes()
    magic, version, total = struct.unpack_from("<4sII", raw, 0)
    if magic != b"glTF" or version != 2 or total != len(raw):
        raise ValueError("invalid GLB")
    pos = 12
    chunks = []
    while pos < len(raw):
        length, kind = struct.unpack_from("<II", raw, pos)
        chunks.append((kind, raw[pos + 8:pos + 8 + length]))
        pos += 8 + length
    return json.loads(chunks[0][1]), chunks[1][1]


def values(gltf, blob, accessor_index):
    acc = gltf["accessors"][accessor_index]
    view = gltf["bufferViews"][acc["bufferView"]]
    offset = view.get("byteOffset", 0) + acc.get("byteOffset", 0)
    count = acc["count"]
    components = {"SCALAR": 1, "VEC2": 2, "VEC3": 3}[acc["type"]]
    fmt = {5123: "H", 5125: "I", 5126: "f"}[acc["componentType"]]
    stride = view.get("byteStride", struct.calcsize("<" + fmt) * components)
    out = []
    for i in range(count):
        p = offset + i * stride
        out.append(struct.unpack_from("<" + fmt * components, blob, p))
    return out


def run(source, output, report, preserve_components=False, largest_component=False):
    gltf, blob = read_glb(source)
    primitives = [p for m in gltf["meshes"] for p in m["primitives"]]
    if len(primitives) != 1:
        raise ValueError("expected one mesh primitive")
    primitive = primitives[0]
    positions = values(gltf, blob, primitive["attributes"]["POSITION"])
    indices = [v[0] for v in values(gltf, blob, primitive["indices"])]
    faces = [tuple(indices[i:i + 3]) for i in range(0, len(indices), 3)]
    if not faces or len(indices) % 3:
        raise ValueError("mesh has no complete triangles")
    # GLB exporters duplicate vertices along UV seams. Weld exact positions for
    # connectivity analysis while preserving the original indexed UV geometry.
    canonical = {}
    welded = []
    for position in positions:
        welded.append(canonical.setdefault(position, len(canonical)))
    neighbors = [[] for _ in canonical]
    for face_index, face in enumerate(faces):
        for vertex in face:
            neighbors[welded[vertex]].append(face_index)
    seen, components = set(), []
    for start in range(len(faces)):
        if start in seen:
            continue
        stack, component = [start], []
        seen.add(start)
        while stack:
            face_index = stack.pop()
            component.append(face_index)
            for vertex in faces[face_index]:
                for other in neighbors[welded[vertex]]:
                    if other not in seen:
                        seen.add(other)
                        stack.append(other)
        components.append(component)
    components.sort(key=len, reverse=True)
    total = len(indices) // 3
    largest_ratio = len(components[0]) / total if total else 0.0
    # A single-photo subject is normally one dominant component. A multi-view
    # scene legitimately contains several disconnected surfaces (ground, walls,
    # props); do not discard them just because no component reaches 70%.
    if preserve_components and largest_component:
        raise ValueError("component preservation and largest-only are mutually exclusive")
    if preserve_components:
        keep_components = components
        keep = [face for component in components for face in component]
        rule = "preserve_scene_components"
    elif largest_component:
        keep = components[0]
        rule = "forced_largest_connected_component"
    elif largest_ratio >= 0.70 and not preserve_components:
        keep = components[0]
        rule = "dominant_largest_connected_component"
    else:
        min_faces = max(32, int(total * 0.0005))
        keep_components = [component for component in components
                           if len(component) >= min_faces]
        if not keep_components:
            keep_components = [components[0]]
        keep = [face for component in keep_components for face in component]
        rule = "all_significant_connected_components" if not preserve_components else "preserve_scene_components"
    new_indices = [v for face_index in keep for v in faces[face_index]]
    kept_positions = [positions[index] for index in set(new_indices)]
    bounds = [
        [min(position[axis] for position in kept_positions) for axis in range(3)],
        [max(position[axis] for position in kept_positions) for axis in range(3)],
    ]
    index_blob = struct.pack("<" + "I" * len(new_indices), *new_indices)
    index_view = {"buffer": 0, "byteOffset": len(blob), "byteLength": len(index_blob)}
    gltf["bufferViews"].append(index_view)
    gltf["accessors"].append({
        "bufferView": len(gltf["bufferViews"]) - 1,
        "componentType": 5125, "count": len(new_indices),
        "type": "SCALAR", "min": [min(new_indices)], "max": [max(new_indices)],
    })
    primitive["indices"] = len(gltf["accessors"]) - 1
    gltf["buffers"][0]["byteLength"] = len(blob) + len(index_blob)
    json_chunk = json.dumps(gltf, separators=(",", ":")).encode()
    json_chunk += b" " * ((4 - len(json_chunk) % 4) % 4)
    bin_chunk = blob + index_blob
    bin_chunk += b"\0" * ((4 - len(bin_chunk) % 4) % 4)
    raw = b"glTF" + struct.pack("<II", 2, 12 + 8 + len(json_chunk) + 8 + len(bin_chunk))
    raw += struct.pack("<II", len(json_chunk), 0x4E4F534A) + json_chunk
    raw += struct.pack("<II", len(bin_chunk), 0x004E4942) + bin_chunk
    output.write_bytes(raw)
    result = {"componentCountBefore": len(components),
              "componentCountAfter": len(keep_components)
              if rule in ("all_significant_connected_components", "preserve_scene_components") else 1,
              "facesBefore": total,
              "facesAfter": len(keep), "removedFaces": total - len(keep),
              "primaryFaceRatio": largest_ratio,
              "primaryBounds": bounds,
              "rule": rule}
    report.write_text(json.dumps(result, indent=2), encoding="utf-8")
    return result


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("source", type=Path)
    parser.add_argument("output", type=Path)
    parser.add_argument("report", type=Path)
    parser.add_argument("--texture", type=Path, default=None,
                        help="accepted for pipeline compatibility; texture is already embedded")
    parser.add_argument("--preserve-components", action="store_true",
                        help="keep all components, including small disconnected subject details")
    parser.add_argument("--largest-component", action="store_true",
                        help="force retaining only the largest mesh component (single object only)")
    args = parser.parse_args()
    print(json.dumps(run(args.source, args.output, args.report,
                         args.preserve_components, args.largest_component)))
