#!/usr/bin/env python3
"""Generate a 25-view orbit set (1 anchor + 3 elevation rings x 8 azimuths).

Cheapest channel: qwen-image-2.1-turbo, ~0.10 CNY per image.

Every view is conditioned on the same anchor image so the subject, clothing
and lighting stay comparable; only the camera moves.

Usage:
  python tools/views_25.py --anchor data/generated/portrait2-raw.png \
      --outdir data/views25/woman --subject "一位年轻成年女性"
"""
from __future__ import annotations

import argparse
import base64
import io
import json
import os
import sys
import time
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

import httpx

BASE_URL = os.environ.get(
    "SF_ALIYUN_BASE_URL", "https://dashscope.aliyuncs.com/api/v1"
).rstrip("/")
ENDPOINT = BASE_URL + "/services/aigc/multimodal-generation/generation"

PRICE = {"qwen-image-2.1-turbo": 0.10, "qwen-image-2.1-pro": 0.25}

SECTOR = {
    0: "正前方",
    45: "右前方 45 度",
    90: "正右方 90 度",
    135: "右后方 135 度",
    180: "正后方 180 度",
    225: "左后方 225 度",
    270: "正左方 270 度",
    315: "左前方 315 度",
}

VISIBLE = {
    0: "正面完整可见，左右两侧各露出一部分",
    45: "右侧面新露出来，正面变窄，左侧面被遮挡",
    90: "只看到右侧面，正面完全不可见，背景整体向右移动",
    135: "看到背面和右侧面，正面基本不可见",
    180: "只看到背面，正面完全不可见，背景换成了人物背后的区域",
    225: "看到背面和左侧面，正面基本不可见",
    270: "只看到左侧面，正面完全不可见，背景整体向左移动",
    315: "左侧面新露出来，正面变窄，右侧面被遮挡",
}

RING = (10, 40, 70)


def view_prompt(az: int, el: int) -> str:
    if el >= 60:
        height = "相机位于高处俯视，镜头向下倾斜约 30 度，能看到头顶和肩部顶面"
    elif el >= 30:
        height = "相机略高于人物，镜头轻微向下，能看到肩部顶面"
    else:
        height = "相机与人物胸口同高，视线水平"
    return (
        "参考图是同一个人物、同一套服装、同一影棚白底。"
        f"新机位：相机在人物{SECTOR[az]}，仰角约 {el} 度，与人物距离不变，镜头始终对准人物中心。"
        f"{height}。相对参考图，{VISIBLE[az]}。"
        "这是一张从新机位重拍的照片，不是对参考图的裁切、缩放或镜像。"
        "保持脸型、发型、服装款式与颜色、光照一致。全身完整入镜。"
        "输出一张完整照片，不要拼图、边框、文字。"
    )


def call(prompt: str, model: str, size: str, key: str, anchor: bytes) -> bytes:
    payload = {
        "model": model,
        "input": {
            "messages": [
                {
                    "role": "user",
                    "content": [
                        {
                            "image": "data:image/png;base64,"
                            + base64.b64encode(anchor).decode("ascii")
                        },
                        {"text": prompt},
                    ],
                }
            ]
        },
        "parameters": {
            "size": size,
            "n": 1,
            "prompt_extend": False,
            "watermark": False,
        },
    }
    with httpx.Client(timeout=httpx.Timeout(300, connect=20)) as client:
        resp = client.post(
            ENDPOINT, headers={"Authorization": f"Bearer {key}"}, json=payload
        )
        if resp.is_error:
            try:
                body = resp.json()
            except ValueError:
                body = {}
            raise RuntimeError(
                f"HTTP {resp.status_code} {body.get('code')} "
                f"{str(body.get('message'))[:160]}"
            )
        content = resp.json()["output"]["choices"][0]["message"]["content"]
        urls = [item["image"] for item in content if "image" in item]
        if not urls:
            raise RuntimeError("no image in response")
        raw = client.get(urls[0], follow_redirects=True)
        raw.raise_for_status()
        return raw.content


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--anchor", required=True)
    ap.add_argument("--outdir", required=True)
    ap.add_argument("--model", default="qwen-image-2.1-turbo")
    ap.add_argument("--size", default="1024*1536")
    ap.add_argument("--workers", type=int, default=4)
    ap.add_argument("--no-anchor-copy", action="store_true")
    args = ap.parse_args()

    key = os.environ.get("DASHSCOPE_API_KEY", "").strip()
    if not key:
        raise SystemExit("DASHSCOPE_API_KEY is not set")

    anchor_path = Path(args.anchor)
    anchor = anchor_path.read_bytes()
    out = Path(args.outdir) / "images"
    out.mkdir(parents=True, exist_ok=True)
    if not args.no_anchor_copy:
        (out / "v000_az000_el10.png").write_bytes(anchor)
        print(f"anchor copied from {anchor_path.name}", flush=True)

    jobs = [
        (az, el)
        for el in RING
        for az in range(0, 360, 45)
        if not (az == 0 and el == 10)
    ]
    t0 = time.time()
    done: list[str] = []
    failed: list[str] = []

    def render(item: tuple[int, int]) -> str | None:
        az, el = item
        name = f"v{az:03d}_az{az:03d}_el{el:02d}.png"
        for attempt in range(1, 4):
            try:
                raw = call(view_prompt(az, el), args.model, args.size, key, anchor)
                (out / name).write_bytes(raw)
                print(f"ok  {name} {len(raw)//1024}KB", flush=True)
                return name
            except Exception as exc:  # rate limits and transient errors
                print(f"err {name} try{attempt} {exc}", flush=True)
                time.sleep(4 * attempt)
        return None

    with ThreadPoolExecutor(max_workers=args.workers) as pool:
        for name in pool.map(render, jobs):
            (done if name else failed).append(name or "?")

    total = len([d for d in done if d != "?"]) + (0 if args.no_anchor_copy else 1)
    cost = total * PRICE.get(args.model, 0.0)
    report = {
        "model": args.model,
        "size": args.size,
        "anchor": str(anchor_path),
        "views": total,
        "failed": [f for f in failed if f != "?"],
        "seconds": round(time.time() - t0, 1),
        "cost_cny": round(cost, 2),
    }
    (Path(args.outdir) / "report.json").write_text(
        json.dumps(report, ensure_ascii=False, indent=2), encoding="utf-8"
    )
    print(
        f"DONE {total}/25 views in {report['seconds']}s ~CNY {report['cost_cny']}",
        flush=True,
    )
    return 0 if not report["failed"] else 2


if __name__ == "__main__":
    sys.exit(main())
