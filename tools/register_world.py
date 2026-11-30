"""Register a finished SV3D/DUSt3R/3DGS world under data/local-worlds/<id>/.

  python tools/register_world.py --id sv3d-jiangnan-bridge \
      --prompt "江南古镇小桥流水" --hero D:/AI/tmp/hero.png \
      --frames D:/AI/tmp/sv3d_576 --ply D:/AI/tmp/sv3d_576/splat.clean.ply \
      --train-json D:/AI/tmp/sv3d_576/train.json \
      --recon-json D:/AI/tmp/sv3d_576/recon_metrics.json \
      --clean-json D:/AI/tmp/sv3d_576/clean.json

The world.json is written as UTF-8 **without BOM** (the backend skips BOM-prefixed files).
"""
import argparse
import json
import shutil
from pathlib import Path

LOCAL_ROOT = Path(__file__).resolve().parents[1] / "data" / "local-worlds"


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--id", required=True)
    ap.add_argument("--prompt", required=True)
    ap.add_argument("--name", default="")
    ap.add_argument("--hero", required=True)
    ap.add_argument("--frames", required=True, help="folder with frame_*.png")
    ap.add_argument("--ply", required=True, help="cleaned 3DGS ply")
    ap.add_argument("--train-json", required=True)
    ap.add_argument("--recon-json", required=True)
    ap.add_argument("--clean-json", default="")
    ap.add_argument("--quality", default="ok")
    ap.add_argument("--quality-reason", default="")
    args = ap.parse_args()

    world = LOCAL_ROOT / args.id
    world.mkdir(parents=True, exist_ok=True)

    shutil.copy2(args.ply, world / "splat.ply")
    shutil.copy2(args.hero, world / "hero.png")

    frames = sorted(Path(args.frames).glob("frame_*.png"))
    frames = [f for f in frames if f.name[6:8].isdigit()]
    view_names = []
    for f in frames:
        shutil.copy2(f, world / f.name)
        view_names.append(f.name)

    train = json.loads(Path(args.train_json).read_text(encoding="utf-8"))
    recon = json.loads(Path(args.recon_json).read_text(encoding="utf-8"))
    clean = json.loads(Path(args.clean_json).read_text(encoding="utf-8")) if args.clean_json else {}

    meta = {
        "name": args.name or f"SV3D · {args.prompt[:24]}",
        "source": "sdxl-turbo + sv3d_u (21 frames, 576) + dust3r + gsplat 3dgs",
        "provider": "local",
        "prompt": args.prompt,
        "promptEn": "",
        "quality": args.quality,
        "qualityReason": args.quality_reason or (
            "21 帧 SV3D 环绕 -> DUSt3R 位姿 -> 3DGS 训练；"
            f"跨视角重叠 {recon.get('overlap')}，对齐损失 {recon.get('alignLoss')}"
        ),
        "images": len(frames),
        "points": recon.get("points"),
        "alignLoss": recon.get("alignLoss"),
        "overlap": recon.get("overlap"),
        "vramPeakGB": recon.get("vramPeakGB"),
        "viewFiles": view_names,
        "splat": True,
        "steps": {
            "recon": {k: recon.get(k) for k in
                      ("images", "modelLoadSeconds", "pairs", "pairInferenceSeconds",
                       "alignSeconds", "alignLoss", "vramPeakGB", "overlap", "points",
                       "extent", "aspect", "quality", "reason", "graph")},
            "splat": train,
            "clean": clean,
        },
        "createdAt": "2026-11-18",
    }
    path = world / "world.json"
    path.write_text(json.dumps(meta, ensure_ascii=False, indent=2), encoding="utf-8")
    raw = path.read_bytes()
    assert not raw.startswith(b"\xef\xbb\xbf"), "world.json must not have a BOM"
    print(json.dumps({"world": str(world), "views": len(view_names),
                      "gaussians": train.get("gaussians"), "plyMB": train.get("plyMB")},
                     ensure_ascii=False))
    print("REGISTER_DONE")


if __name__ == "__main__":
    main()
