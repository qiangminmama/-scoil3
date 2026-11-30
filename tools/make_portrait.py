"""Generate a single portrait via DashScope and cut out the background.

Usage:
  python tools/make_portrait.py --prompt "..." --out data/generated/portrait.png

The DashScope image models return opaque RGB, so the background is removed
locally: flood-fill the near-uniform studio backdrop, refine with GrabCut,
then feather the alpha edge.
"""
from __future__ import annotations

import argparse
import io
import os
import sys
import time

import httpx
import numpy as np
from PIL import Image

BASE_URL = os.environ.get(
    "SF_ALIYUN_BASE_URL", "https://dashscope.aliyuncs.com/api/v1"
).rstrip("/")
ENDPOINT = BASE_URL + "/services/aigc/multimodal-generation/generation"


def generate(prompt: str, model: str, size: str, key: str) -> bytes:
    payload = {
        "model": model,
        "input": {"messages": [{"role": "user", "content": [{"text": prompt}]}]},
        "parameters": {
            "size": size,
            "n": 1,
            "prompt_extend": False,
            "watermark": False,
        },
    }
    with httpx.Client(timeout=httpx.Timeout(300, connect=20)) as client:
        resp = client.post(
            ENDPOINT,
            headers={"Authorization": f"Bearer {key}"},
            json=payload,
        )
        if resp.is_error:
            try:
                body = resp.json()
            except ValueError:
                body = {}
            raise SystemExit(
                f"HTTP {resp.status_code} code={body.get('code')} "
                f"msg={str(body.get('message'))[:200]}"
            )
        content = resp.json()["output"]["choices"][0]["message"]["content"]
        urls = [item["image"] for item in content if "image" in item]
        if not urls:
            raise SystemExit("no image in response")
        raw = client.get(urls[0], follow_redirects=True)
        raw.raise_for_status()
        return raw.content


def cutout(src: Image.Image) -> Image.Image:
    rgb = np.asarray(src.convert("RGB"), dtype=np.float32)
    h, w, _ = rgb.shape

    # Background colour: median of a 6px frame around the border.
    band = np.concatenate(
        [
            rgb[:6].reshape(-1, 3),
            rgb[-6:].reshape(-1, 3),
            rgb[:, :6].reshape(-1, 3),
            rgb[:, -6:].reshape(-1, 3),
        ]
    )
    bg = np.median(band, axis=0)

    dist = np.linalg.norm(rgb - bg, axis=2)
    near_bg = (dist < 26).astype(np.uint8)

    # Flood fill the backdrop from the border so interior light clothing is kept.
    ff = near_bg.copy()
    mask = np.zeros((h + 2, w + 2), np.uint8)
    import cv2

    seeds = [
        (x, 0) for x in range(0, w, 8)
    ] + [(x, h - 1) for x in range(0, w, 8)] + [
        (0, y) for y in range(0, h, 8)
    ] + [(w - 1, y) for y in range(0, h, 8)]
    for x, y in seeds:
        if ff[y, x]:
            cv2.floodFill(ff, mask, (int(x), int(y)), 2, loDiff=0, upDiff=0)
    background = ff == 2
    person = (~background).astype(np.uint8) * 255

    # Keep the largest connected component, drop backdrop specks.
    n, labels, stats, _ = cv2.connectedComponentsWithStats(person, 8)
    if n > 1:
        biggest = 1 + int(np.argmax(stats[1:, cv2.CC_STAT_AREA]))
        person = np.where(labels == biggest, 255, 0).astype(np.uint8)
    kernel = np.ones((5, 5), np.uint8)
    person = cv2.morphologyEx(person, cv2.MORPH_CLOSE, kernel, iterations=2)
    person = cv2.morphologyEx(person, cv2.MORPH_OPEN, kernel, iterations=1)

    # GrabCut refines the boundary using real colour statistics.
    gc = np.full((h, w), cv2.GC_BGD, np.uint8)
    gc[person > 0] = cv2.GC_PR_FGD
    inner = cv2.erode(person, np.ones((25, 25), np.uint8))
    gc[inner > 0] = cv2.GC_FGD
    bgm = np.zeros((1, 65), np.float64)
    fgm = np.zeros((1, 65), np.float64)
    bgr = cv2.cvtColor(rgb.astype(np.uint8), cv2.COLOR_RGB2BGR)
    try:
        cv2.grabCut(bgr, gc, None, bgm, fgm, 4, cv2.GC_INIT_WITH_MASK)
        refined = np.where(
            (gc == cv2.GC_FGD) | (gc == cv2.GC_PR_FGD), 255, 0
        ).astype(np.uint8)
        if refined.sum() > 0.02 * 255 * h * w:
            person = refined
    except cv2.error:
        pass

    # Soft alpha: feather the binary edge so hair does not look pasted on.
    alpha = cv2.GaussianBlur(person, (0, 0), 1.2).astype(np.float32) / 255.0
    # Recover semi-transparency inside the transition band from colour distance.
    edge = cv2.dilate(person, np.ones((9, 9), np.uint8))
    edge = cv2.erode(edge, np.ones((3, 3), np.uint8))
    band = (edge > 0) & (person == 0)
    soft = np.clip((dist - 12.0) / 34.0, 0.0, 1.0)
    alpha[band] = soft[band] * 0.9

    out = np.dstack([rgb.astype(np.uint8), (alpha * 255).astype(np.uint8)])
    return Image.fromarray(out, "RGBA")


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--prompt", required=True)
    ap.add_argument("--out", required=True)
    ap.add_argument("--size", default="1024*1536")
    ap.add_argument(
        "--models",
        default="qwen-image-2.1-pro,qwen-image-2.1-turbo",
        help="comma separated, first success wins",
    )
    ap.add_argument("--raw", default="", help="keep the opaque original here")
    args = ap.parse_args()

    key = os.environ.get("DASHSCOPE_API_KEY", "").strip()
    if not key:
        raise SystemExit("DASHSCOPE_API_KEY is not set")

    last = None
    raw = None
    for model in [m.strip() for m in args.models.split(",") if m.strip()]:
        try:
            print(f"[gen] model={model} size={args.size}", flush=True)
            raw = generate(args.prompt, model, args.size, key)
            print(f"[gen] ok model={model} bytes={len(raw)}", flush=True)
            break
        except SystemExit as exc:
            print(f"[gen] fail model={model}: {exc}", flush=True)
            last = exc
    if raw is None:
        return 1

    src = Image.open(io.BytesIO(raw))
    print(f"[img] {src.format} {src.mode} {src.size}", flush=True)
    os.makedirs(os.path.dirname(os.path.abspath(args.out)), exist_ok=True)
    if args.raw:
        src.save(args.raw)
    t0 = time.time()
    cut = cutout(src)
    cut.save(args.out)
    print(f"[cut] {args.out} {cut.mode} {cut.size} in {time.time() - t0:.1f}s", flush=True)
    return 0


if __name__ == "__main__":
    sys.exit(main())
