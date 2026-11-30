import json

import cv2
import numpy as np
from industrial_cad.metrology import evaluate_deviation
import pytest
from pydantic import ValidationError

from industrial_cad.models import (
    BracketParameters,
    FeatureOperation,
    ModelEdit,
    feature_tree,
)
from industrial_cad.service import design_id
from industrial_cad.sessions import DesignSessions
from industrial_cad.model_client import _parse_ollama_response
from industrial_cad.sketch_models import Point2D
from industrial_cad.sketch_recognition import (
    _profile_is_simple,
    classify_sketch,
    create_envelope_document,
    recognize_sketch,
)


def test_default_bracket_is_valid_and_deterministic():
    first = BracketParameters()
    second = BracketParameters()
    assert design_id(first) == design_id(second)
    assert len(design_id(first)) == 24


def test_parameter_change_changes_design_id():
    assert design_id(BracketParameters()) != design_id(
        BracketParameters(base_length=140)
    )


def test_rejects_hole_too_close_to_edge():
    with pytest.raises(ValidationError, match="clearance"):
        BracketParameters(hole_diameter=10, hole_edge_distance=6)


def test_rejects_vertical_plate_wider_than_base():
    with pytest.raises(ValidationError, match="Vertical plate"):
        BracketParameters(base_width=80, vertical_thickness=80)


def test_design_session_keeps_versions(tmp_path):
    sessions = DesignSessions(tmp_path)
    created = sessions.create(BracketParameters())
    updated = BracketParameters(vertical_height=110)
    sessions.save(
        created["session_id"], 2, updated, "立板提高到110", "立板高度已修改。", []
        , [
            FeatureOperation(
                feature_id="vertical_sketch",
                parameter="vertical_height",
                previous=90,
                value=110,
            )
        ]
    )
    current = sessions.get(created["session_id"])
    assert current["version"] == 2
    assert current["parameters"].vertical_height == 110
    assert [item["version"] for item in sessions.history(created["session_id"])] == [2, 1]


def test_feature_tree_is_ordered_and_reflects_parameters():
    nodes = feature_tree(BracketParameters(vertical_height=110, inside_radius=0))
    assert [node.id for node in nodes] == [
        "part_properties",
        "base_sketch",
        "base_extrude",
        "vertical_sketch",
        "vertical_extrude",
        "hole_pattern",
        "inside_fillet",
    ]
    assert nodes[3].parameters["height"] == 110
    assert nodes[-1].status == "suppressed"


def test_model_operations_must_match_parameter_diff():
    current = BracketParameters()
    edit = ModelEdit(
        parameters=BracketParameters(vertical_height=110),
        operations=[
            FeatureOperation(
                feature_id="vertical_sketch",
                parameter="vertical_height",
                previous=90,
                value=110,
            )
        ],
        summary="立板高度已修改。",
    )
    edit.validate_against(current)

    edit.operations[0].previous = 80
    with pytest.raises(ValueError, match="do not match"):
        edit.validate_against(current)


def test_parses_deepseek_ollama_response_with_thinking_text():
    content = """<think>internal reasoning</think>
{"parameters":{"template":"angle_bracket","units":"mm","part_number":"BRK-001","material":"Q235B","base_length":120,"base_width":80,"base_thickness":8,"vertical_height":110,"vertical_thickness":8,"hole_diameter":10,"hole_count":4,"hole_edge_distance":15,"inside_radius":10},"operations":[{"feature_id":"vertical_sketch","parameter":"vertical_height","previous":90,"value":110}],"summary":"立板高度修改为110毫米。","assumptions":[]}"""
    raw = json.dumps({"message": {"role": "assistant", "content": content}})
    edit = _parse_ollama_response(raw)
    edit.validate_against(BracketParameters())
    assert edit.parameters.vertical_height == 110


def test_recognizes_generic_profile_and_hole():
    image = np.full((400, 500), 255, dtype=np.uint8)
    cv2.rectangle(image, (60, 70), (440, 330), 0, 8)
    cv2.circle(image, (160, 200), 35, 0, 8)
    cv2.circle(image, (340, 200), 35, 0, 8)
    ok, encoded = cv2.imencode(".png", image)
    assert ok

    document = recognize_sketch(encoded.tobytes(), width_mm=190, depth_mm=12)

    assert document.features[0].distance == 12
    assert document.features[1].type == "pocket"
    assert document.features[1].depth == 12
    assert document.profiles[0].role == "outer"
    assert len([profile for profile in document.profiles if profile.role == "hole"]) >= 2
    xs = [point.x for point in document.profiles[0].points]
    assert max(xs) - min(xs) == pytest.approx(190, abs=1)


def _encode_sketch(image):
    ok, encoded = cv2.imencode(".png", image)
    assert ok
    return encoded.tobytes()


def test_rejects_architectural_electrical_plan_as_non_part_sketch():
    image = np.full((600, 800), 255, dtype=np.uint8)
    cv2.rectangle(image, (45, 45), (755, 555), 0, 3)
    for y in range(100, 520, 70):
        cv2.line(image, (100, y), (700, y), 0, 2)
    for x in range(130, 700, 95):
        cv2.circle(image, (x, 170), 12, 0, 2)
        cv2.line(image, (x, 360), (x + 45, 400), 0, 2)
    for x in range(110, 700, 40):
        cv2.putText(image, "E1", (x, 535), cv2.FONT_HERSHEY_SIMPLEX, 0.45, 0, 1)

    with pytest.raises(ValueError, match="工程图|尺寸标注"):
        recognize_sketch(_encode_sketch(image), width_mm=190, depth_mm=12)


def test_rejects_multiple_orthographic_views():
    image = np.full((500, 700), 255, dtype=np.uint8)
    cv2.rectangle(image, (50, 70), (280, 250), 0, 5)
    cv2.rectangle(image, (380, 70), (650, 250), 0, 5)
    cv2.rectangle(image, (50, 320), (280, 450), 0, 5)
    with pytest.raises(ValueError, match="工程图|多视图"):
        recognize_sketch(_encode_sketch(image), width_mm=100, depth_mm=10)


def test_builds_partial_pocket_feature():
    image = np.full((400, 500), 255, dtype=np.uint8)
    cv2.rectangle(image, (60, 70), (440, 330), 0, 8)
    cv2.circle(image, (250, 200), 40, 0, 8)
    document = recognize_sketch(
        _encode_sketch(image),
        width_mm=190,
        depth_mm=12,
        pocket_depth_mm=5,
    )
    assert [feature.type for feature in document.features] == ["extrude", "pocket"]
    assert document.features[1].depth == 5
    assert "局部切除" in document.assumptions[-1]


def test_builds_revolved_feature_from_section_profile():
    image = np.full((400, 500), 255, dtype=np.uint8)
    cv2.rectangle(image, (100, 60), (400, 340), 0, 8)
    document = recognize_sketch(
        _encode_sketch(image),
        width_mm=60,
        depth_mm=10,
        operation="revolve",
    )
    assert len(document.features) == 1
    assert document.features[0].type == "revolve"
    assert document.features[0].angle == 360


def test_rejects_invalid_partial_pocket_depth():
    image = np.full((400, 500), 255, dtype=np.uint8)
    cv2.rectangle(image, (60, 70), (440, 330), 0, 8)
    with pytest.raises(ValueError, match="局部切除深度"):
        recognize_sketch(
            _encode_sketch(image),
            width_mm=190,
            depth_mm=12,
            pocket_depth_mm=12,
        )


def test_recognizes_rectangular_plate_with_connected_engineering_lines():
    image = np.full((500, 500), 255, dtype=np.uint8)
    cv2.rectangle(image, (60, 50), (440, 450), 0, 5)
    cv2.line(image, (60, 250), (440, 250), 0, 3)
    cv2.line(image, (250, 50), (250, 450), 0, 3)
    for center in [(140, 130), (360, 130), (140, 370), (360, 370)]:
        cv2.circle(image, center, 22, 0, 4)

    document = recognize_sketch(
        _encode_sketch(image), width_mm=60, depth_mm=10
    )

    outer = document.profiles[0]
    assert len(outer.points) == 4
    assert len([profile for profile in document.profiles if profile.role == "hole"]) == 4


def test_detects_self_intersecting_profile():
    points = [
        Point2D(x=0, y=0),
        Point2D(x=10, y=10),
        Point2D(x=0, y=10),
        Point2D(x=10, y=0),
    ]
    assert not _profile_is_simple(points)


def test_rejects_dense_assembly_drawing_instead_of_extruding_silhouette():
    image = np.full((500, 600), 255, dtype=np.uint8)
    cv2.rectangle(image, (70, 90), (500, 420), 0, 5)
    for radius in range(35, 135, 12):
        cv2.circle(image, (300, 280), radius, 0, 3)
    for y in range(110, 400, 18):
        cv2.line(image, (90, y), (480, 420 - (y - 110) // 2), 0, 3)
    for x in range(100, 500, 25):
        cv2.circle(image, (x, 150 + x % 90), 8, 0, 2)

    raw = _encode_sketch(image)
    _, assessment = classify_sketch(raw)
    assert assessment.document_type == "assembly_engineering_drawing"
    assert assessment.generation_level == "L0"
    with pytest.raises(ValueError, match="总成工程图"):
        recognize_sketch(raw, width_mm=422, depth_mm=300)


def test_builds_explicit_l0_installation_envelope():
    image = np.full((300, 400), 255, dtype=np.uint8)
    cv2.rectangle(image, (30, 30), (370, 270), 0, 4)
    document = create_envelope_document(
        _encode_sketch(image), width_mm=422, height_mm=349, depth_mm=300
    )
    assert document.assessment.generation_level == "L0"
    assert document.features[0].distance == 300


def test_metrology_gate_passes_sub_two_mm_cloud():
    grid = np.stack(
        np.meshgrid(np.arange(10.0), np.arange(10.0), [0.0]), axis=-1
    ).reshape(-1, 3)
    report = evaluate_deviation(
        grid, grid + np.array([0.0, 0.0, 1.0]), voxel_mm=0
    )
    assert report.passed
    assert report.p95_mm == 1.0


def test_metrology_gate_rejects_excessive_deviation():
    grid = np.stack(
        np.meshgrid(np.arange(10.0), np.arange(10.0), [0.0]), axis=-1
    ).reshape(-1, 3)
    report = evaluate_deviation(
        grid, grid + np.array([0.0, 0.0, 3.0]), voxel_mm=0
    )
    assert not report.passed
    assert report.p95_mm == 3.0

