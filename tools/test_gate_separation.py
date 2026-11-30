"""Regression test for the claim in docs/consistency-gate-calibration.md:

  the coarse gate passes a view set whose geometry has drifted,
  the reprojection gate fails it.

Builds three synthetic view sets (clean / 0.1 m drift / 0.4 m drift), runs both
gates on each, and asserts the separation.  No network, no GPU.

  python tools/test_gate_separation.py
"""
import json
import subprocess
import sys
import tempfile
from pathlib import Path

HERE = Path(__file__).resolve().parent


def run(args):
    proc = subprocess.run([sys.executable] + args, capture_output=True, text=True)
    return proc.returncode, proc.stdout + proc.stderr


def build(folder, drift_m):
    code, out = run([str(HERE / "make_synthetic_views.py"), "--out", str(folder),
                     "--views", "3", "--step-deg", "4",
                     "--drift-m", str(drift_m), "--drift-view", "1"])
    assert code == 0, out
    return folder


def reprojection(folder):
    report = folder / "repro.json"
    code, out = run([str(HERE / "reprojection_check.py"), "--views", str(folder),
                     "--out", str(report)])
    data = json.loads(report.read_text(encoding="utf-8"))
    assert code in (0, 2), out
    return data["verdict"], data


def coarse(folder):
    report = folder / "coarse.json"
    code, out = run([str(HERE / "consistency_gate.py"), "--views", str(folder),
                     "--glob", "view_*.png", "--out", str(report)])
    data = json.loads(report.read_text(encoding="utf-8"))
    assert code in (0, 2), out
    return data["verdict"]


def main():
    with tempfile.TemporaryDirectory() as tmp:
        tmp = Path(tmp)
        results = {}
        for name, drift in (("clean", 0.0), ("drift10", 0.1), ("drift40", 0.4)):
            folder = build(tmp / name, drift)
            results[name] = {"reprojection": reprojection(folder)[0],
                             "coarse": coarse(folder)}
            print(name, results[name], flush=True)

        assert results["clean"]["reprojection"] == "pass", results
        assert results["drift10"]["reprojection"] in ("warn", "fail"), results
        assert results["drift40"]["reprojection"] == "fail", results
        # The coarse gate is expected to miss the drift; if this ever starts
        # failing, the calibration doc is out of date, not the code.
        assert results["drift40"]["coarse"] == "pass", results
        print("TEST_GATE_SEPARATION_OK")


if __name__ == "__main__":
    main()
