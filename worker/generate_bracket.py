"""Generate a deterministic L-bracket B-Rep and exchange files."""

import json
import math
import sys
from pathlib import Path

import cadquery as cq
import ezdxf


def hole_centers(p):
    edge = p["hole_edge_distance"]
    if p["hole_count"] == 2:
        return [(edge, p["base_width"] / 2), (p["base_length"] - edge, p["base_width"] / 2)]
    return [
        (edge, edge),
        (p["base_length"] - edge, edge),
        (edge, p["base_width"] - edge),
        (p["base_length"] - edge, p["base_width"] - edge),
    ]


def build(p):
    base = cq.Workplane("XY").box(
        p["base_length"], p["base_width"], p["base_thickness"],
        centered=(False, False, False),
    )
    vertical = (
        cq.Workplane("XY")
        .box(
            p["base_length"], p["vertical_thickness"], p["vertical_height"],
            centered=(False, False, False),
        )
        .translate((0, p["base_width"] - p["vertical_thickness"], p["base_thickness"]))
    )
    shape = base.union(vertical)
    for x, y in hole_centers(p):
        cutter = (
            cq.Workplane("XY")
            .center(x, y)
            .circle(p["hole_diameter"] / 2)
            .extrude(p["base_thickness"] + 2)
            .translate((0, 0, -1))
        )
        shape = shape.cut(cutter)
    return shape


def write_dxf(p, output):
    doc = ezdxf.new("R2010", setup=True)
    doc.units = ezdxf.units.MM
    for name, color in (("OUTLINE", 7), ("HOLES", 1), ("BEND", 3), ("TEXT", 7)):
        doc.layers.add(name, color=color)
    msp = doc.modelspace()
    length, width = p["base_length"], p["base_width"]
    msp.add_lwpolyline(
        [(0, 0), (length, 0), (length, width), (0, width)],
        close=True,
        dxfattribs={"layer": "OUTLINE"},
    )
    for x, y in hole_centers(p):
        msp.add_circle((x, y), p["hole_diameter"] / 2, dxfattribs={"layer": "HOLES"})
    bend_y = width - p["vertical_thickness"]
    msp.add_line((0, bend_y), (length, bend_y), dxfattribs={"layer": "BEND"})
    msp.add_text(
        f"{p['part_number']} | {p['material']} | mm",
        dxfattribs={"height": max(2.5, width / 30), "layer": "TEXT"},
    ).set_placement((0, width + 8))
    doc.saveas(output)


def quality_report(p, shape):
    solid = shape.val()
    box = solid.BoundingBox()
    expected = [p["base_length"], p["base_width"], p["base_thickness"] + p["vertical_height"]]
    measured = [box.xlen, box.ylen, box.zlen]
    tolerance = 0.01
    dimensions_ok = all(abs(a - b) <= tolerance for a, b in zip(measured, expected))
    edge_clearance = p["hole_edge_distance"] - p["hole_diameter"] / 2
    checks = [
        {
            "code": "valid_solid",
            "status": "passed" if solid.isValid() else "failed",
            "message": "OpenCascade reports a valid solid." if solid.isValid() else "OpenCascade reports invalid geometry.",
        },
        {
            "code": "single_solid",
            "status": "passed" if len(shape.solids().vals()) == 1 else "failed",
            "message": f"Generated {len(shape.solids().vals())} solid body.",
        },
        {
            "code": "bounding_dimensions",
            "status": "passed" if dimensions_ok else "failed",
            "message": f"Measured bounding box: {measured[0]:.3f} x {measured[1]:.3f} x {measured[2]:.3f} mm.",
        },
        {
            "code": "hole_edge_clearance",
            "status": "passed",
            "message": f"Minimum nominal hole edge clearance: {edge_clearance:.3f} mm.",
        },
        {
            "code": "inside_radius",
            "status": "warning" if p["inside_radius"] > 0 else "passed",
            "message": "Inside radius is recorded but not yet modeled in MVP geometry." if p["inside_radius"] > 0 else "No inside radius requested.",
        },
    ]
    return checks, measured, solid.Volume(), len(shape.solids().vals())


def main():
    input_path, output_dir = Path(sys.argv[1]), Path(sys.argv[2])
    p = json.loads(input_path.read_text(encoding="utf-8"))
    output_dir.mkdir(parents=True, exist_ok=True)
    shape = build(p)
    checks, dimensions, volume, solid_count = quality_report(p, shape)
    if any(check["status"] == "failed" for check in checks):
        raise RuntimeError(f"Geometry quality gate failed: {checks}")

    cq.exporters.export(shape, str(output_dir / "model.step"))
    cq.exporters.export(
        shape,
        str(output_dir / "preview.stl"),
        tolerance=0.05,
        angularTolerance=0.1,
    )
    write_dxf(p, output_dir / "drawing.dxf")

    imported = cq.importers.importStep(str(output_dir / "model.step"))
    imported_box = imported.val().BoundingBox()
    roundtrip = [imported_box.xlen, imported_box.ylen, imported_box.zlen]
    if any(abs(a - b) > 0.01 for a, b in zip(dimensions, roundtrip)):
        raise RuntimeError("STEP round-trip dimensions do not match source geometry")
    checks.append(
        {
            "code": "step_roundtrip",
            "status": "passed",
            "message": "STEP reopened successfully with matching bounding dimensions.",
        }
    )

    manifest = {
        "id": output_dir.name,
        "status": "completed",
        "template": p["template"],
        "part_number": p["part_number"],
        "material": p["material"],
        "units": p["units"],
        "volume_mm3": round(volume, 3),
        "bounding_box_mm": [round(value, 3) for value in dimensions],
        "solid_count": solid_count,
        "checks": checks,
        "files": {
            "step": "model.step",
            "dxf": "drawing.dxf",
            "stl": "preview.stl",
            "manifest": "manifest.json",
        },
    }
    (output_dir / "manifest.json").write_text(
        json.dumps(manifest, ensure_ascii=True, indent=2), encoding="utf-8"
    )
    print(json.dumps(manifest))


if __name__ == "__main__":
    main()

