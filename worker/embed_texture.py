import json
import struct
import sys
from pathlib import Path


def main(glb_path, texture_path):
    glb = Path(glb_path)
    texture = Path(texture_path).read_bytes()
    raw = bytearray(glb.read_bytes())
    magic, version, total = struct.unpack_from("<4sII", raw, 0)
    if magic != b"glTF" or version != 2:
        raise ValueError("Invalid GLB")
    json_len, json_type = struct.unpack_from("<II", raw, 12)
    if json_type != 0x4E4F534A:
        raise ValueError("Missing JSON chunk")
    json_start = 20
    document = json.loads(bytes(raw[json_start:json_start + json_len]))
    bin_header = json_start + json_len
    bin_len, bin_type = struct.unpack_from("<II", raw, bin_header)
    if bin_type != 0x004E4942:
        raise ValueError("Missing BIN chunk")
    bin_start = bin_header + 8
    binary = bytearray(raw[bin_start:bin_start + bin_len])
    while len(binary) % 4:
        binary.append(0)
    image_offset = len(binary)
    binary.extend(texture)
    while len(binary) % 4:
        binary.append(0)
    buffer_views = document.setdefault("bufferViews", [])
    view_index = len(buffer_views)
    buffer_views.append({"buffer": 0, "byteOffset": image_offset,
                         "byteLength": len(texture)})
    images = document.setdefault("images", [{}])
    images[0].pop("uri", None)
    images[0]["bufferView"] = view_index
    images[0]["mimeType"] = "image/png"
    document["buffers"][0]["byteLength"] = len(binary)
    encoded = json.dumps(document, separators=(",", ":")).encode()
    while len(encoded) % 4:
        encoded += b" "
    new_total = 12 + 8 + len(encoded) + 8 + len(binary)
    output = bytearray(struct.pack("<4sII", b"glTF", 2, new_total))
    output.extend(struct.pack("<II", len(encoded), 0x4E4F534A))
    output.extend(encoded)
    output.extend(struct.pack("<II", len(binary), 0x004E4942))
    output.extend(binary)
    glb.write_bytes(output)


if __name__ == "__main__":
    main(sys.argv[1], sys.argv[2])
