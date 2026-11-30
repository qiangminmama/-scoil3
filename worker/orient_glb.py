"""Apply the SpatialForge canonical upright orientation to a GLB scene."""

import json
import struct
import sys
from pathlib import Path


def main(path: Path):
    raw = bytearray(path.read_bytes())
    magic, version, total = struct.unpack_from("<4sII", raw, 0)
    if magic != b"glTF" or version != 2 or total != len(raw):
        raise ValueError("Invalid GLB")
    json_len, json_type = struct.unpack_from("<II", raw, 12)
    if json_type != 0x4E4F534A:
        raise ValueError("Missing JSON chunk")
    start = 20
    document = json.loads(bytes(raw[start:start + json_len]))

    asset = document.setdefault("asset", {})
    extras = asset.setdefault("extras", {})
    if extras.get("spatialforgeCoordinateSystem") == "canonical-upright-rx180":
        return

    # OpenMVS results in this pipeline use the opposite vertical orientation
    # from the canonical viewer/UE asset convention. Wrap existing roots so
    # their local transforms remain untouched.
    rotation = [1, 0, 0, 0, 0, -1, 0, 0, 0, 0, -1, 0, 0, 0, 0, 1]
    nodes = document.setdefault("nodes", [])
    scene = document.setdefault("scenes", [{}])[document.get("scene", 0)]
    roots = list(scene.get("nodes", []))
    nodes.append({"name": "SpatialForge_Upright", "matrix": rotation, "children": roots})
    scene["nodes"] = [len(nodes) - 1]
    extras["spatialforgeCoordinateSystem"] = "canonical-upright-rx180"

    encoded = json.dumps(document, separators=(",", ":")).encode()
    encoded += b" " * ((4 - len(encoded) % 4) % 4)
    bin_header = start + json_len
    bin_len, bin_type = struct.unpack_from("<II", raw, bin_header)
    bin_start = bin_header + 8
    binary = raw[bin_start:bin_start + bin_len]
    output = bytearray(struct.pack("<4sII", b"glTF", 2,
                                   12 + 8 + len(encoded) + 8 + len(binary)))
    output.extend(struct.pack("<II", len(encoded), 0x4E4F534A))
    output.extend(encoded)
    output.extend(struct.pack("<II", len(binary), bin_type))
    output.extend(binary)
    path.write_bytes(output)


if __name__ == "__main__":
    main(Path(sys.argv[1]))
