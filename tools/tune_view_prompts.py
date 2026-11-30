#!/usr/bin/env python3
"""Measure how much real camera motion each view prompt actually produces.

Photogrammetry only works when the four frames have parallax. This harness
renders the same scene with several prompt strategies and reports the
inter-frame difference so prompt changes can be judged by numbers, not vibes.

Usage:
  python tools/tune_view_prompts.py --scene "..." --strategy orbit,parallax
"""
import argparse
import json
import os
import sys
import time
from pathlib import Path

import numpy as np
from PIL import Image

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from app.aliyun_images import request_image          # noqa: E402
from app.generated_views import parallax_report      # noqa: E402

ANCHOR = (
    "{scene}。一张真实摄影照片，35mm 镜头，柔和自然光，"
    "前景、中景、远景都有可辨认的固定细节。单张完整画面，不要拼图、分格、文字。"
)

# (azimuth, Chinese side description, what becomes newly visible)
VIEWS = (
    (70, "主体右侧约 70 度", "主体的右侧面新露出来，左侧面被遮挡"),
    (145, "主体右后方约 145 度", "看到主体背面和右侧面，正面基本不可见"),
    (-70, "主体左侧约 70 度", "主体的左侧面新露出来，右侧面被遮挡"),
)

STRATEGIES = {
    # what the app ships today
    "baseline": (
        "场景描述：{scene}。以参考图为同一个静态三维场景，仅让相机{desc}，"
        "仍朝向原来的中心主体。保持至少 70% 画面内容重叠，保持焦距、光照、"
        "物体位置、形状和表面细节。必须产生前景与背景不同的位移和遮挡变化。"
        "不能只裁切、缩放、平移整张图片，也不能重画另一处相似场景。"
        "输出一张完整照片，不要拼图、边框、文字。"
    ),
    # ask for a fresh photo from a new camera position, not an edit
    "orbit": (
        "参考图是同一个场景。现在相机绕主体转到{desc}的位置，拍摄同一场景的另一张照片。"
        "这是一张全新拍摄的照片，不是对参考图的修图：透视、遮挡关系、背景必须随新机位改变。"
        "保持物体形状、材质、颜色和光照不变。{visible}。"
        "输出一张完整照片，不要拼图、边框、文字。"
    ),
    # describe the expected parallax explicitly
    "parallax": (
        "参考图是同一个场景。新机位：相机在{desc}，与主体距离不变，镜头仍朝向主体中心。"
        "相对参考图，相机横向移动了约主体宽度的四分之一，因此前景相对背景产生明显横向位移，"
        "{visible}。这是一张从新机位重拍的照片，不是对参考图的裁切、缩放或轻微修改。"
        "保持物体形状、材质、颜色和光照不变。输出一张完整照片，不要拼图、边框、文字。"
    ),
    # rotate the scene instead of moving the camera
    "turntable": (
        "参考图是同一个场景。把整个场景绕竖直轴旋转 {az} 度，相当于从{desc}观察。"
        "旋转后{visible}。物体本身的形状、材质、颜色和光照不变，但画面构图必须改变。"
        "这是一张新照片，不要复用参考图的构图。输出一张完整照片，不要拼图、边框、文字。"
    ),
}


def run(scene: str, strategy: str, outdir: Path) -> dict:
    key = os.environ.get("DASHSCOPE_API_KEY", "").strip()
    if not key:
        raise SystemExit("DASHSCOPE_API_KEY is not set")
    model = os.environ.get("SF_IMAGE_MODEL", "qwen-image-2.1-turbo")
    outdir.mkdir(parents=True, exist_ok=True)

    t0 = time.time()
    anchor = request_image(ANCHOR.format(scene=scene), key, model)
    (outdir / "front.png").write_bytes(anchor)

    views = [anchor]
    template = STRATEGIES[strategy]
    for az, desc, visible in VIEWS:
        prompt = template.format(scene=scene, az=az, desc=desc, visible=visible)
        views.append(request_image(prompt, key, model, anchor))
    for (az, _, _), raw in zip(VIEWS, views[1:]):
        (outdir / f"az{az}.png").write_bytes(raw)

    report = parallax_report(views)
    report.update({"strategy": strategy, "scene": scene, "seconds": round(time.time() - t0, 1)})
    (outdir / "report.json").write_text(json.dumps(report, ensure_ascii=False, indent=2), encoding="utf-8")
    return report


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--scene", required=True)
    ap.add_argument("--strategy", default="orbit")
    ap.add_argument("--outdir", default="data/prompt-tuning")
    args = ap.parse_args()

    strategies = [s.strip() for s in args.strategy.split(",") if s.strip()]
    results = []
    for name in strategies:
        if name not in STRATEGIES:
            raise SystemExit(f"unknown strategy {name}; choose from {', '.join(STRATEGIES)}")
        out = Path(args.outdir) / name
        print(f"[{name}] generating…", flush=True)
        try:
            report = run(args.scene, name, out)
        except Exception as exc:                    # keep the sweep going
            print(f"[{name}] FAILED {type(exc).__name__}: {exc}", flush=True)
            continue
        results.append(report)
        print(f"[{name}] maxMeanAbsDiff={report['maxMeanAbsDiff']} "
              f"maxChangedPercent={report['maxChangedPercent']} seconds={report['seconds']}", flush=True)

    Path(args.outdir).mkdir(parents=True, exist_ok=True)
    (Path(args.outdir) / "summary.json").write_text(
        json.dumps(results, ensure_ascii=False, indent=2), encoding="utf-8")
    print("SUMMARY", json.dumps([{k: r[k] for k in ("strategy", "maxMeanAbsDiff", "maxChangedPercent")}
                                 for r in results], ensure_ascii=False), flush=True)


if __name__ == "__main__":
    main()
