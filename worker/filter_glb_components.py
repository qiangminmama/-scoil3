"""Filter disconnected GLB triangles without decoding its embedded texture."""

import argparse
import json
import math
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


def _bbox_and_area(positions, faces, component):
    """Bounding box and surface area of one connected component."""
    lo = [math.inf, math.inf, math.inf]
    hi = [-math.inf, -math.inf, -math.inf]
    area = 0.0
    for face_index in component:
        a, b, c = (positions[index] for index in faces[face_index])
        for point in (a, b, c):
            for axis in range(3):
                value = point[axis]
                if value < lo[axis]:
                    lo[axis] = value
                if value > hi[axis]:
                    hi[axis] = value
        ab = [b[axis] - a[axis] for axis in range(3)]
        ac = [c[axis] - a[axis] for axis in range(3)]
        cross = [ab[1] * ac[2] - ab[2] * ac[1],
                 ab[2] * ac[0] - ab[0] * ac[2],
                 ab[0] * ac[1] - ab[1] * ac[0]]
        area += 0.5 * math.sqrt(sum(value * value for value in cross))
    return lo, hi, area


def _bbox_gap(a, b):
    """Shortest distance between two axis-aligned boxes (0 when they touch)."""
    total = 0.0
    for axis in range(3):
        gap = max(0.0, max(a[0][axis] - b[1][axis], b[0][axis] - a[1][axis]))
        total += gap * gap
    return math.sqrt(total)


def valid_surface_faces(positions, faces):
    """Drop exactly collapsed triangles and same-winding index duplicates.

    Do not merge close vertices or opposite sides of thin geometry. Process
    coordinates in chunks so the extra work stays bounded on 2M-face exports.
    """
    import numpy as np
    vertices = np.asarray(positions, dtype=np.float64)
    if not np.isfinite(vertices).all():
        raise ValueError("non-finite vertex positions")
    ids = np.asarray(faces, dtype=np.uint32)
    keep = np.ones(len(ids), dtype=bool)
    for start in range(0, len(ids), 65536):
        block = ids[start:start + 65536]
        a, b, c = vertices[block].transpose(1, 0, 2)
        keep[start:start+len(block)] = np.any(np.cross(b-a, c-a) != 0, axis=1)
    collapsed = int(len(ids) - keep.sum())
    # Rotate to the smallest vertex index without reversing winding.
    rotation = (ids.argmin(axis=1)[:, None] + np.arange(3)) % 3
    canonical = np.take_along_axis(ids, rotation, axis=1)
    del rotation
    packed = np.ascontiguousarray(canonical).view("V12").ravel()
    _, first = np.unique(packed, return_index=True)
    unique = np.zeros(len(ids), dtype=bool)
    unique[first] = True
    duplicate = int(np.count_nonzero(keep & ~unique))
    return [faces[i] for i in np.flatnonzero(keep & unique)], collapsed, duplicate


def run(source, output, report, preserve_components=False,
        remove_floating=False, floating_margin=0.15,
        max_floating_area_ratio=0.15):
    gltf, blob = read_glb(source)
    primitives = [p for m in gltf["meshes"] for p in m["primitives"]]
    if len(primitives) != 1:
        raise ValueError("expected one mesh primitive")
    primitive = primitives[0]
    if primitive.get("mode", 4) != 4:
        raise ValueError("only indexed triangles can be cleaned")
    positions = values(gltf, blob, primitive["attributes"]["POSITION"])
    indices = [v[0] for v in values(gltf, blob, primitive["indices"])]
    if not indices or len(indices) % 3 or max(indices) >= len(positions):
        raise ValueError("invalid triangle indices")
    original_count = len(indices) // 3
    faces = [tuple(indices[i:i + 3]) for i in range(0, len(indices), 3)]
    del indices
    collapsed = duplicates = 0
    if remove_floating:
        faces, collapsed, duplicates = valid_surface_faces(positions, faces)
    if not faces:
        raise ValueError("no non-degenerate triangles")
    # Weld exact positions for connectivity only. Preserve original UV seams.
    canonical = {}
    welded = [canonical.setdefault(position, len(canonical)) for position in positions]
    neighbors = [[] for _ in canonical]
    del canonical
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
    del neighbors, seen, welded
    components.sort(key=len, reverse=True)
    total = len(faces)
    largest_ratio = len(components[0]) / total if total else 0.0
    # A single-photo subject is normally one dominant component. A multi-view
    # scene legitimately contains several disconnected surfaces (ground, walls,
    # props); do not discard them just because no component reaches 70%.
    kept_components = None
    if largest_ratio >= 0.70 and not preserve_components:
        keep_components = [components[0]]
        rule = "dominant_largest_connected_component"
    else:
        # Preserve-mode is used for scene / single-image assets where a small
        # detached detail (a handle, glasses, a hat) is real geometry. Keep the
        # floor low; the floating-island pass below handles obvious noise.
        min_faces = 1 if preserve_components else max(32, int(total * 0.0005))
        keep_components = [component for component in components
                           if len(component) >= min_faces]
        if not keep_components:
            keep_components = [components[0]]
        rule = "all_significant_connected_components" if not preserve_components else "preserve_scene_components"

    floating_removed = []
    if remove_floating and len(keep_components) > 1:
        # A single-image generator can hallucinate detached slabs (the observed
        # "shoulder wings"). Keep legitimately separate details, but drop small
        # components that sit far outside the dominant body. This is deliberately
        # geometric: a hat or handle overlaps the body's expanded bbox, while a
        # floating slab does not.
        measured = [(component, *_bbox_and_area(positions, faces, component))
                    for component in keep_components]
        main = max(measured, key=lambda item: len(item[0]))
        main_lo, main_hi, main_area = main[1], main[2], main[3]
        main_size = max(main_hi[axis] - main_lo[axis] for axis in range(3))
        threshold = max(1e-6, floating_margin * main_size)
        total_area = sum(item[3] for item in measured) or 1.0
        survivors = [main]
        for item in measured:
            if item is main:
                continue
            component, lo, hi, area = item
            area_ratio = area / total_area
            gap = _bbox_gap((main_lo, main_hi), (lo, hi))
            far = gap > threshold
            if far and area_ratio < max_floating_area_ratio:
                floating_removed.append({
                    "faces": len(component),
                    "areaRatio": round(area_ratio, 6),
                    "gap": round(gap, 6),
                    "bbox": [[round(value, 6) for value in lo],
                             [round(value, 6) for value in hi]],
                })
            else:
                survivors.append(item)
        keep_components = [item[0] for item in survivors]
        if floating_removed:
            rule += "+remove_floating_islands"

    keep = sorted(face for component in keep_components for face in component)
    new_indices = [v for face_index in keep for v in faces[face_index]]
    kept_positions = [positions[index] for index in set(new_indices)]
    bounds = [
        [min(position[axis] for position in kept_positions) for axis in range(3)],
        [max(position[axis] for position in kept_positions) for axis in range(3)],
    ]
    index_blob = struct.pack("<" + "I" * len(new_indices), *new_indices)
    accessor_index = primitive["indices"]
    index_accessor = gltf["accessors"][accessor_index]
    index_view = gltf["bufferViews"][index_accessor["bufferView"]]
    index_offset = index_view.get("byteOffset", 0) + index_accessor.get("byteOffset", 0)
    shared_view = any(
        other is not index_accessor and other.get("bufferView") == index_accessor["bufferView"]
        for other in gltf["accessors"]
    )
    # Filtering only removes triangles, so the new index block fits in the old
    # one. Overwrite it in place instead of appending a second ~10 MB index
    # buffer to every multi-million-face asset.
    can_reuse = (
        not shared_view
        and not index_accessor.get("byteOffset", 0)
        and index_accessor["componentType"] == 5125
        and "byteStride" not in index_view
        and index_offset + len(index_blob) <= len(blob)
        and index_view.get("byteLength", 0) >= len(index_blob)
    )
    if can_reuse:
        patched = bytearray(blob)
        patched[index_offset:index_offset + len(index_blob)] = index_blob
        index_view["byteLength"] = len(index_blob)
        index_accessor["count"] = len(new_indices)
        index_accessor["min"] = [min(new_indices)]
        index_accessor["max"] = [max(new_indices)]
        gltf["buffers"][0]["byteLength"] = len(blob)
        bin_chunk = bytes(patched)
    else:
        index_view = {"buffer": 0, "byteOffset": len(blob), "byteLength": len(index_blob)}
        gltf["bufferViews"].append(index_view)
        gltf["accessors"].append({
            "bufferView": len(gltf["bufferViews"]) - 1,
            "componentType": 5125, "count": len(new_indices),
            "type": "SCALAR", "min": [min(new_indices)], "max": [max(new_indices)],
        })
        primitive["indices"] = len(gltf["accessors"]) - 1
        gltf["buffers"][0]["byteLength"] = len(blob) + len(index_blob)
        bin_chunk = blob + index_blob
    json_chunk = json.dumps(gltf, separators=(",", ":")).encode()
    json_chunk += b" " * ((4 - len(json_chunk) % 4) % 4)
    bin_chunk += b"\0" * ((4 - len(bin_chunk) % 4) % 4)
    raw = b"glTF" + struct.pack("<II", 2, 12 + 8 + len(json_chunk) + 8 + len(bin_chunk))
    raw += struct.pack("<II", len(json_chunk), 0x4E4F534A) + json_chunk
    raw += struct.pack("<II", len(bin_chunk), 0x004E4942) + bin_chunk
    output.write_bytes(raw)
    result = {"componentCountBefore": len(components),
              "componentCountAfter": len(keep_components),
              "facesBefore": original_count, "collapsedFacesRemoved": collapsed,
              "duplicateFacesRemoved": duplicates,
              "facesAfter": len(keep), "removedFaces": original_count - len(keep),
              "primaryFaceRatio": largest_ratio,
              "primaryBounds": bounds,
              "floatingRemoved": floating_removed,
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
                        help="keep every significant component (GPU scene reconstruction)")
    parser.add_argument("--remove-floating", action="store_true",
                        help="drop small components far outside the dominant body")
    parser.add_argument("--floating-margin", type=float, default=0.15,
                        help="bbox gap as a fraction of the main component's largest side")
    parser.add_argument("--max-floating-area-ratio", type=float, default=0.15,
                        help="only remove floating islands below this share of total area")
    args = parser.parse_args()
    print(json.dumps(run(args.source, args.output, args.report,
                         args.preserve_components, args.remove_floating,
                         args.floating_margin, args.max_floating_area_ratio)))
