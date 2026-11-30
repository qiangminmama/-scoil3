"""Quick GLB audit: container stats, texture coverage, geometry extents.

Reads a GLB without third-party deps beyond numpy, so it works in the
project venv.  Reports the share of texture pixels that are the OpenMVS
"no valid view" fill colour, which is the cheapest proxy for how much of
the surface has no photographic evidence.
"""

import json
import struct
import sys
from pathlib import Path

import numpy as np
from PIL import Image


def read_glb(path: Path):
    data = path.read_bytes()
    magic, version, length = struct.unpack_from("<III", data, 0)
    assert magic == 0x46546C67, "not a GLB"
    off = 12
    chunks = {}
    while off < length:
        clen, ctype = struct.unpack_from("<II", data, off)
        body = data[off + 8: off + 8 + clen]
        chunks[ctype] = body
        off += 8 + clen + ((4 - clen % 4) % 4 if clen % 4 else 0)
    return json.loads(chunks[0x4E4F534A].decode("utf-8")), chunks.get(0x004E4942, b"")


def main():
    p = Path(sys.argv[1])
    gltf, binc = read_glb(p)
    print("file", p.name, "%.2f MB" % (p.stat().st_size / 1e6))
    print("meshes", len(gltf.get("meshes", [])), "materials", len(gltf.get("materials", [])),
          "images", len(gltf.get("images", [])), "textures", len(gltf.get("textures", [])))
    for i, img in enumerate(gltf.get("images", [])):
        bv = gltf["bufferViews"][img["bufferView"]]
        start = bv.get("byteOffset", 0)
        blob = binc[start: start + bv["byteLength"]]
        mime = img.get("mimeType", "?")
        print(f"image{i} {mime} {len(blob)/1e6:.2f} MB")
        if not mime.startswith("image/"):
            continue
        out = p.with_name(f"tex{i}.png")
        try:
            import io
            im = Image.open(io.BytesIO(blob)).convert("RGB")
        except Exception as e:
            print("  decode failed", e)
            continue
        a = np.asarray(im).astype(np.int16)
        print("  size", im.size, "mean RGB", a.reshape(-1, 3).mean(0).round(1))
        flat = a.reshape(-1, 3)
        uniq, counts = np.unique(flat, axis=0, return_counts=True)
        order = np.argsort(-counts)[:5]
        total = flat.shape[0]
        for k in order:
            print("  colour", tuple(int(x) for x in uniq[k]),
                  "%.1f%%" % (100.0 * counts[k] / total))
        # OpenMVS fills unseen faces with a saturated orange/magenta patch
        r, g, b = flat[:, 0], flat[:, 1], flat[:, 2]
        orange = (r > 200) & (g > 90) & (g < 190) & (b < 90)
        magenta = (r > 200) & (b > 200) & (g < 110)
        print("  fill-like pixels: orange %.1f%%  magenta %.1f%%" % (
            100.0 * orange.mean(), 100.0 * magenta.mean()))
        if i == 0:
            im.save(out)
            print("  saved", out.name)
    pos_total = 0
    for m in gltf.get("meshes", []):
        for prim in m.get("primitives", []):
            acc = gltf["accessors"][prim["attributes"]["POSITION"]]
            pos_total += acc["count"]
            print("prim draw=%s verts=%d min=%s max=%s" % (
                prim.get("mode", 4), acc["count"],
                [round(x, 3) for x in acc.get("min", [])],
                [round(x, 3) for x in acc.get("max", [])]))


if __name__ == "__main__":
    main()
