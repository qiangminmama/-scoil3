"""Synthetic checks for depth_warp_views.py (no GPU, no network).

  python tools/test_depth_warp.py

Scene: a background plane at z=4 m with a foreground square at z=2 m.  The
square's border is a depth discontinuity and must be culled, and the identity
view must reproduce every other pixel exactly.
"""
import sys
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parent))
from depth_warp_views import depth_edge_mask, warp_view  # noqa: E402


def make_scene(n=64):
    z = np.full((n, n), 4.0, dtype=np.float32)
    z[20:44, 20:44] = 2.0
    rng = np.random.default_rng(0)
    img = rng.integers(0, 255, (n, n, 3), dtype=np.uint8)
    return img, z


def main():
    img, z = make_scene()
    K = (64.0, 64.0, 32.0, 32.0)
    I = np.eye(3)
    zero = np.zeros(3)

    edge = depth_edge_mask(z, edge_tau=0.1)
    assert edge.sum() > 0, "discontinuity was not detected"
    # Central differences vanish at the square's corners, so only the middle of
    # each side is required to be marked.
    assert edge[19:21, 22:42].all(), "top edge missing"
    assert edge[43:45, 22:42].all(), "bottom edge missing"
    assert edge[22:42, 19:21].all(), "left edge missing"
    assert edge[22:42, 43:45].all(), "right edge missing"
    assert not edge[:15, :].any(), "flat background must not be marked as edge"

    _, mask_no_cull = warp_view(img, z, K, I, zero, edge_tau=1e9)
    colour, mask = warp_view(img, z, K, I, zero, edge_tau=0.1)
    assert mask_no_cull.all(), "identity view without culling must be fully observed"
    assert np.array_equal(mask, ~edge), "identity view should only lose the edge pixels"
    assert np.array_equal(colour[mask], img[mask]), "identity view must reproduce colour"

    shifted_colour, shifted_mask = warp_view(img, z, K, I, np.array([0.05, 0.0, 0.0]), edge_tau=0.1)
    assert shifted_mask.sum() > 0, "shifted view produced no observations"
    print("edge pixels", int(edge.sum()), "of", z.size)
    print("identity observed", int(mask.sum()), "of", z.size)
    print("shifted observed", int(shifted_mask.sum()))
    cli_check(img, z)
    print("TEST_DEPTH_WARP_OK")


def cli_check(img, z):
    """Run the real entry point on files and check the report it writes."""
    import json
    import tempfile
    from PIL import Image
    import depth_warp_views

    with tempfile.TemporaryDirectory() as tmp:
        tmp = Path(tmp)
        Image.fromarray(img).save(tmp / "hero.png")
        np.save(tmp / "depth.npy", z)
        poses = {"fx": 64.0, "fy": 64.0, "cx": 32.0, "cy": 32.0, "views": [
            {"name": "identity", "R": np.eye(3).tolist(), "t": [0, 0, 0]},
            {"name": "shift", "R": np.eye(3).tolist(), "t": [0.05, 0, 0]},
        ]}
        (tmp / "poses.json").write_text(json.dumps(poses), encoding="utf-8")
        argv = sys.argv
        sys.argv = ["depth_warp_views.py", "--image", str(tmp / "hero.png"),
                    "--depth", str(tmp / "depth.npy"), "--poses", str(tmp / "poses.json"),
                    "--out", str(tmp / "out"), "--edge-tau", "0.1"]
        try:
            depth_warp_views.main()
        finally:
            sys.argv = argv
        report = json.loads((tmp / "out" / "report.json").read_text(encoding="utf-8"))
        assert report["edge_tau"] == 0.1
        assert report["source_edge_fraction"] > 0
        assert len(report["views"]) == 2
        print("cli report edge fraction", report["source_edge_fraction"])


if __name__ == "__main__":
    main()
