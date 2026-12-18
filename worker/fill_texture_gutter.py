"""Dilate baked atlas colours into the UV gutter.

The texture bake only rasterises the texels covered by UV charts. Everything
between charts keeps the atlas' initial colour, which is black. Charts are
spaced about one texel apart, so any bilinear or mipmap lookup at a chart border
picks that black up and paints it onto the model: the surface looks like someone
drew dark lines along every fold.

Fix: rasterise UV coverage at the texture's own resolution, then copy the
nearest covered texel's colour into every uncovered one. `scipy`'s distance
transform returns those nearest-neighbour indices in one pass.

Geometry, accessors and the remaining maps are left byte-identical: the GLB is
rewritten at container level (only the image buffer views change) instead of
being re-exported through trimesh, which would re-encode every attribute.

    python fill_texture_gutter.py model.glb --out model-fixed.glb
"""
from __future__ import annotations

import argparse
import io
import json
import struct
from pathlib import Path

import numpy as np
from PIL import Image, ImageDraw

# Map slot -> (material group, material key). The group is None for top-level
# entries and a dict for the pbrMetallicRoughness sub-object.
SLOTS = {
    "base": ("pbrMetallicRoughness", "baseColorTexture"),
    "normal": (None, "normalTexture"),
    "occlusion": (None, "occlusionTexture"),
    "metallicRoughness": ("pbrMetallicRoughness", "metallicRoughnessTexture"),
}

COMPONENT = {5120: np.int8, 5121: np.uint8, 5122: np.int16,
             5123: np.uint16, 5125: np.uint32, 5126: np.float32}
WIDTH = {"SCALAR": 1, "VEC2": 2, "VEC3": 3, "VEC4": 4, "MAT4": 16}


def read_glb(path: Path) -> tuple[dict, bytes]:
    data = path.read_bytes()
    magic, version, _ = struct.unpack_from("<III", data, 0)
    if magic != 0x46546C67:
        raise ValueError(f"{path} is not a GLB")
    if version != 2:
        raise ValueError(f"{path}: GLB version {version} is not supported")
    offset, doc, binary = 12, None, b""
    while offset + 8 <= len(data):
        length, kind = struct.unpack_from("<II", data, offset)
        body = data[offset + 8: offset + 8 + length]
        if kind == 0x4E4F534A:
            doc = json.loads(body.decode("utf-8"))
        elif kind == 0x004E4942:
            binary = body
        offset += 8 + length
    if doc is None:
        raise ValueError(f"{path}: no JSON chunk")
    return doc, binary


def write_glb(path: Path, doc: dict, binary: bytes, views: list[bytes]) -> None:
    """Re-pack buffer views in order, keeping the JSON otherwise unchanged."""
    buffer = bytearray()
    for index, (view, blob) in enumerate(zip(doc["bufferViews"], views)):
        while len(buffer) % 4:
            buffer.append(0)
        view["byteOffset"] = len(buffer)
        view["byteLength"] = len(blob)
        buffer.extend(blob)
    if doc.get("buffers"):
        doc["buffers"][0]["byteLength"] = len(buffer)
    raw = json.dumps(doc, separators=(",", ":")).encode("utf-8")
    raw += b" " * ((4 - len(raw) % 4) % 4)
    while len(buffer) % 4:
        buffer.append(0)
    total = 12 + 8 + len(raw) + 8 + len(buffer)
    with path.open("wb") as handle:
        handle.write(struct.pack("<III", 0x46546C67, 2, total))
        handle.write(struct.pack("<II", len(raw), 0x4E4F534A))
        handle.write(raw)
        handle.write(struct.pack("<II", len(buffer), 0x004E4942))
        handle.write(bytes(buffer))


def split_views(doc: dict, binary: bytes) -> list[bytes]:
    views = []
    for view in doc["bufferViews"]:
        start = view.get("byteOffset", 0)
        views.append(binary[start:start + view["byteLength"]])
    return views


def accessor(doc: dict, views: list[bytes], index: int) -> np.ndarray:
    spec = doc["accessors"][index]
    dtype = np.dtype(COMPONENT[spec["componentType"]]).newbyteorder("<")
    width = WIDTH[spec["type"]]
    view = doc["bufferViews"][spec["bufferView"]]
    blob = views[spec["bufferView"]]
    base = spec.get("byteOffset", 0)
    count = spec["count"]
    stride = view.get("byteStride") or dtype.itemsize * width
    if stride == dtype.itemsize * width:
        array = np.frombuffer(blob, dtype=dtype, count=count * width, offset=base)
        return array.reshape(count, width)
    rows = np.frombuffer(blob, dtype=np.uint8, count=stride * count, offset=base)
    rows = rows.reshape(count, stride)[:, :dtype.itemsize * width]
    return np.ascontiguousarray(rows).view(dtype).reshape(count, width)


def uv_mask(uv: np.ndarray, faces: np.ndarray, size: int) -> np.ndarray:
    """Texels touched by the UV triangles, rasterised with PIL polygons."""
    canvas = Image.new("L", (size, size), 0)
    draw = ImageDraw.Draw(canvas)
    points = np.empty((len(uv), 2), dtype=np.float64)
    points[:, 0] = uv[:, 0] * size
    # glTF UVs start bottom-left; image rows start at the top.
    points[:, 1] = (1.0 - uv[:, 1]) * size
    for a, b, c in points[faces]:
        draw.polygon([(a[0], a[1]), (b[0], b[1]), (c[0], c[1])], fill=255)
    return np.asarray(canvas) > 0


def fill_gutter(image: Image.Image, mask: np.ndarray, margin: int = 6) -> Image.Image:
    from scipy import ndimage

    rgb = np.asarray(image.convert("RGB"))
    if mask.shape != rgb.shape[:2]:
        raise ValueError(f"mask {mask.shape} does not match image {rgb.shape[:2]}")
    if mask.all() or not mask.any():
        return image
    # Nearest covered texel for every texel, and how far it is. Only the band
    # within `margin` texels is filled: a full fill turns the empty atlas space
    # into noise, which triples the PNG for no visible gain.
    distance, (rows, cols) = ndimage.distance_transform_edt(
        ~mask, return_distances=True, return_indices=True)
    filled = rgb.copy()
    band = (~mask) & (distance <= max(1, margin))
    filled[band] = rgb[rows[band], cols[band]]
    return Image.fromarray(filled)


def run(path: Path, out: Path, maps: tuple[str, ...] = ("base",),
        margin: int = 6) -> dict:
    doc, binary = read_glb(path)
    views = split_views(doc, binary)
    materials = doc.get("materials", [])
    textures = doc.get("textures", [])
    images = doc.get("images", [])
    report = {"path": str(path), "maps": {}}

    for slot in maps:
        group, key = SLOTS[slot]
        # image index -> (material index, primitive spec) that owns it
        todo: dict[int, list[tuple[np.ndarray, np.ndarray]]] = {}
        for mesh in doc.get("meshes", []):
            for primitive in mesh.get("primitives", []):
                material_index = primitive.get("material")
                attributes = primitive.get("attributes", {})
                if material_index is None or "TEXCOORD_0" not in attributes:
                    continue
                if material_index >= len(materials):
                    continue
                material = materials[material_index]
                holder = material.get(group, {}) if group else material
                if key not in holder:
                    continue
                texture_index = holder[key].get("index", 0)
                if texture_index >= len(textures):
                    continue
                image_index = textures[texture_index].get("source")
                if image_index is None or image_index >= len(images):
                    continue
                uv = accessor(doc, views, attributes["TEXCOORD_0"]).astype(np.float64)[:, :2]
                if "indices" in primitive:
                    faces = accessor(doc, views, primitive["indices"]).reshape(-1, 3)
                else:
                    faces = np.arange(len(uv), dtype=np.int64).reshape(-1, 3)
                todo.setdefault(image_index, []).append((uv, faces))

        for image_index, pairs in todo.items():
            image = images[image_index]
            if "bufferView" not in image:
                continue
            blob = views[image["bufferView"]]
            picture = Image.open(io.BytesIO(blob))
            picture.load()
            uv, faces = pairs[0]
            mask = uv_mask(uv, faces, picture.width)
            filled = fill_gutter(picture, mask, margin)
            if filled is picture:
                report["maps"][slot] = {"image": image_index, "filled": False,
                                        "coverage": round(float(mask.mean()), 3)}
                continue
            buffer = io.BytesIO()
            filled.save(buffer, format="PNG", optimize=True)
            views[image["bufferView"]] = buffer.getvalue()
            image["mimeType"] = "image/png"
            report["maps"][slot] = {
                "image": image_index,
                "filled": True,
                "size": [picture.width, picture.height],
                "coverage": round(float(mask.mean()), 3),
                "before": len(blob),
                "after": len(buffer.getvalue()),
            }
    write_glb(out, doc, binary, views)
    report["bytes"] = out.stat().st_size
    return report


def main() -> int:
    parser = argparse.ArgumentParser()
    parser.add_argument("glb")
    parser.add_argument("--out", default=None)
    parser.add_argument("--maps", default="base")
    parser.add_argument("--margin", type=int, default=6,
                        help="how many texels of gutter to fill (default 6)")
    args = parser.parse_args()
    source = Path(args.glb)
    out = Path(args.out) if args.out else source
    maps = tuple(item.strip() for item in args.maps.split(",") if item.strip())
    for name in maps:
        if name not in SLOTS:
            parser.error(f"unknown map {name!r}; pick from {sorted(SLOTS)}")
    report = run(source, out, maps, args.margin)
    print("RESULT " + json.dumps(report))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
