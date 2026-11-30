"""Build a generic prismatic part from a validated SketchDocument."""

import json
import sys
from pathlib import Path

import cadquery as cq
import ezdxf


def wire(points):
    coordinates = [(point["x"], point["y"]) for point in points]
    return cq.Workplane("XY").polyline(coordinates).close()


def main():
    input_path, output_dir = Path(sys.argv[1]), Path(sys.argv[2])
    document = json.loads(input_path.read_text(encoding="utf-8"))
    output_dir.mkdir(parents=True, exist_ok=True)
    profiles = {profile["id"]: profile for profile in document["profiles"]}
    feature = document["features"][0]
    outer = next(
        profiles[profile_id]
        for profile_id in feature["profile_ids"]
        if profiles[profile_id]["role"] == "outer"
    )
    if feature["type"] == "extrude":
        shape = wire(outer["points"]).extrude(feature["distance"])
    elif feature["type"] == "revolve":
        shape = wire(outer["points"]).revolve(
            feature["angle"], (0, 0), (0, 1)
        )
    else:
        raise RuntimeError("First feature does not create a solid")

    for feature in document["features"][1:]:
        if feature["type"] != "pocket":
            raise RuntimeError(f"Unsupported feature: {feature['type']}")
        for profile_id in feature["profile_ids"]:
            cutter = wire(profiles[profile_id]["points"]).extrude(feature["depth"])
            shape = shape.cut(cutter)

    solid = shape.val()
    valid_solid = solid.isValid()
    solid_count = len(shape.solids().vals())
    if not valid_solid or solid_count != 1:
        raise RuntimeError("Sketch produced invalid or multiple solids")
    box = solid.BoundingBox()
    dimensions = [box.xlen, box.ylen, box.zlen]
    cq.exporters.export(shape, str(output_dir / "model.step"))
    cq.exporters.export(shape, str(output_dir / "preview.stl"), tolerance=0.05, angularTolerance=0.1)

    dxf = ezdxf.new("R2010", setup=True)
    dxf.units = ezdxf.units.MM
    modelspace = dxf.modelspace()
    for profile in document["profiles"]:
        layer = "OUTER" if profile["role"] == "outer" else "HOLES"
        if layer not in dxf.layers:
            dxf.layers.add(layer, color=7 if layer == "OUTER" else 1)
        modelspace.add_lwpolyline(
            [(point["x"], point["y"]) for point in profile["points"]],
            close=True,
            dxfattribs={"layer": layer},
        )
    dxf.saveas(output_dir / "drawing.dxf")

    imported = cq.importers.importStep(str(output_dir / "model.step"))
    imported_box = imported.val().BoundingBox()
    roundtrip = [imported_box.xlen, imported_box.ylen, imported_box.zlen]
    roundtrip_ok = all(abs(a - b) <= 0.01 for a, b in zip(dimensions, roundtrip))
    checks = [
        {"code": "valid_solid", "status": "passed" if valid_solid else "failed", "message": "OpenCascade reports a valid solid." if valid_solid else "OpenCascade reports invalid geometry."},
        {"code": "single_solid", "status": "passed" if solid_count == 1 else "failed", "message": "Generated one solid body." if solid_count == 1 else f"Generated {solid_count} solid bodies."},
        {"code": "step_roundtrip", "status": "passed" if roundtrip_ok else "failed", "message": "STEP reopened with matching dimensions." if roundtrip_ok else "STEP dimensions changed after export."},
    ]
    assessment = document.get("assessment") or {}
    if assessment.get("generation_level") == "L0":
        checks.append({"code": "generation_level", "status": "warning", "message": "L0 installation envelope only; not a manufacturing model."})
    else:
        checks.append({"code": "source_inference", "status": "warning", "message": "Profile geometry was inferred from a raster sketch and requires engineering review."})
    for unresolved in assessment.get("unresolved", []):
        checks.append({"code": "unresolved_input", "status": "warning", "message": unresolved})
    if not roundtrip_ok:
        raise RuntimeError("STEP round-trip dimensions do not match")
    manifest = {
        "id": output_dir.name,
        "status": "completed",
        "template": f"generic_sketch_{document['features'][0]['type']}",
        "part_number": "SKETCH-PART",
        "material": "unspecified",
        "units": "mm",
        "volume_mm3": round(solid.Volume(), 3),
        "bounding_box_mm": [round(value, 3) for value in dimensions],
        "solid_count": solid_count,
        "checks": checks,
        "files": {"step": "model.step", "dxf": "drawing.dxf", "stl": "preview.stl", "manifest": "manifest.json"},
    }
    (output_dir / "manifest.json").write_text(json.dumps(manifest, indent=2), encoding="utf-8")
    print(json.dumps(manifest))


if __name__ == "__main__":
    main()
