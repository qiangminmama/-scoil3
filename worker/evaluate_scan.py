import argparse
import json
from dataclasses import asdict

from industrial_cad.metrology import evaluate_deviation, load_ply_xyz


def main():
    parser = argparse.ArgumentParser(
        description="Compare a reconstructed point cloud with metrology ground truth."
    )
    parser.add_argument("reference", help="Laser/CMM reference cloud in millimeters")
    parser.add_argument("candidate", help="Reconstructed cloud in millimeters")
    parser.add_argument("--threshold-mm", type=float, default=2.0)
    parser.add_argument("--voxel-mm", type=float, default=0.5)
    parser.add_argument("--align", action="store_true")
    parser.add_argument("--output")
    args = parser.parse_args()
    report = evaluate_deviation(
        load_ply_xyz(args.reference),
        load_ply_xyz(args.candidate),
        threshold_mm=args.threshold_mm,
        voxel_mm=args.voxel_mm,
        align=args.align,
    )
    text = json.dumps(asdict(report), ensure_ascii=False, indent=2)
    if args.output:
        report.write(args.output)
    print(text)
    raise SystemExit(0 if report.passed else 1)


if __name__ == "__main__":
    main()
