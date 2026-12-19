import json
from pathlib import Path

from worker import pixal_job


def test_normal_bake_uses_decimated_decoded_shape():
    prompt = json.loads(
        (Path(__file__).resolve().parents[1] / "worker/pixal3d_api.json").read_text(
            encoding="utf-8"
        )
    )
    result = pixal_job.apply_quality(prompt, "high")
    assert result["224"]["inputs"]["high_poly"] == ["186n", 0]
    assert result["224"]["inputs"]["resolution"] == 4096
    node = result["186n"]
    assert node["class_type"] == "DecimateMesh"
    # The VRAM barrier must forward the decoded high poly, never the remesh.
    assert node["inputs"]["mesh"] == ["free_join", 0]
    assert result["free_join"]["class_type"] == "FreeVramJoin"
    assert result["free_join"]["inputs"]["trigger"] == ["93", 0]
    assert result["93"]["class_type"] == "VaeDecodeTextureTrellis"
    assert result["free_join"]["inputs"]["mesh"] == ["202", 0]
    assert result["202"]["class_type"] == "GetMeshInfo"
    assert result["202"]["inputs"]["mesh"] == ["92", 0]
    assert result["92"]["class_type"] == "VaeDecodeShapeTrellis"
    assert node["inputs"]["target_face_count"] == pixal_job.HIGH_NORMAL_HIGH_POLY_FACES
    # AO still reads the cheaper remesh surface.
    assert result["233"]["inputs"]["high_poly"] == [pixal_job.BAKE_HIGH_POLY, 0]
    assert result["186"]["inputs"]["target_face_count"] == 2_000_000
