"""Extract base-colour and normal textures from generated GLBs into an SR dataset.

Run on the GPU host:  python extract_dataset.py --out-dir /opt/wm-data/sr/dataset
"""
from __future__ import annotations

import argparse
import hashlib
import io
import json
import struct
from pathlib import Path

from PIL import Image


def parse_glb(path: Path):
    data = path.read_bytes()
    magic, _version, length = struct.unpack_from("<4sII", data, 0)
    if magic != b"glTF":
        return None, None
    offset = 12
    doc = None
    binary = b""
    while offset + 8 <= length:
        clen, ctype = struct.unpack_from("<II", data, offset)
        body = data[offset + 8: offset + 8 + clen]
        if ctype == 0x4E4F534A:
            doc = json.loads(body.decode("utf-8"))
        elif ctype == 0x004E4942:
            binary = body
        offset += 8 + clen
    return doc, binary


def image_blob(doc, binary, image_index):
    image = doc["images"][image_index]
    bv = doc["bufferViews"][image["bufferView"]]
    start = bv.get("byteOffset", 0)
    return binary[start:start + bv["byteLength"]], image.get("mimeType", "")


SLOTS = {
    "base": ("pbrMetallicRoughness", "baseColorTexture"),
    "normal": (None, "normalTexture"),
}


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--out-dir", default="/opt/wm-data/sr/dataset")
    ap.add_argument("--min-size", type=int, default=1024)
    ap.add_argument("globs", nargs="*", default=[
        "/root/spatialforge-rebuild/jobs/*/mvs/mesh.glb",
        "/opt/wm-data/comfy/output/3d/*.glb",
    ])
    args = ap.parse_args()
    out = Path(args.out_dir)
    for task in SLOTS:
        (out / task).mkdir(parents=True, exist_ok=True)

    import glob
    paths = []
    for pattern in args.globs:
        paths.extend(sorted(glob.glob(pattern)))
    seen_hashes = set()
    manifest = []
    for path in paths:
        try:
            doc, binary = parse_glb(Path(path))
        except Exception:
            continue
        if not doc:
            continue
        textures = doc.get("textures", [])
        images = doc.get("images", [])
        source_tag = Path(path).parent.parent.name if path.startswith("/root/") else Path(path).stem
        for material in doc.get("materials", []):
            for task, (group, key) in SLOTS.items():
                holder = material.get(group, {}) if group else material
                if key not in holder:
                    continue
                tex_index = holder[key].get("index", 0)
                if tex_index >= len(textures):
                    continue
                image_index = textures[tex_index].get("source")
                if image_index is None or image_index >= len(images) or "bufferView" not in images[image_index]:
                    continue
                try:
                    blob, mime = image_blob(doc, binary, image_index)
                    digest = hashlib.sha1(blob).hexdigest()
                    if digest in seen_hashes:
                        continue
                    im = Image.open(io.BytesIO(blob))
                    width, height = im.size
                    if min(width, height) < args.min_size:
                        continue
                    seen_hashes.add(digest)
                    ext = ".png" if "png" in mime.lower() or im.format == "PNG" else ".jpg"
                    name = f"{len(manifest):04d}_{task}_{source_tag}_{width}{ext}"
                    target = out / task / name
                    target.write_bytes(blob)
                    manifest.append({"task": task, "file": str(target), "size": [width, height],
                                     "source": str(path), "sha1": digest})
                except Exception:
                    continue
        print(f"scanned {path}: total {len(manifest)}", flush=True)
    (out / "manifest.json").write_text(json.dumps(manifest, indent=2), encoding="utf-8")
    for task in SLOTS:
        items = [m for m in manifest if m["task"] == task]
        print(f"{task}: {len(items)} images", flush=True)
        for item in items:
            print(f"  {item['file']} {item['size']}", flush=True)


if __name__ == "__main__":
    main()
