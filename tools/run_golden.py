"""Golden-set regression runner for the prompt -> world pipeline.

Runs every prompt in data/golden/prompts.json through tools/prompt_pipeline.py
and writes a report table (JSON + markdown) under data/golden/. Compare runs
before/after swapping any pipeline stage (translator, hero model, view
generator, reconstructor, 3DGS trainer) — the point is to catch regressions
the train-view PSNR cannot see.

    python tools/run_golden.py [--only orbit] [--limit N] [--seed 7]
"""
from __future__ import annotations

import argparse
import json
import subprocess
import sys
import time
from datetime import datetime
from pathlib import Path

HERE = Path(__file__).resolve().parent
PROJECT = HERE.parent
GOLDEN = PROJECT / "data" / "golden"


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--only", choices=("orbit",), default=None)
    ap.add_argument("--limit", type=int, default=None)
    ap.add_argument("--seed", type=int, default=7)
    args = ap.parse_args()

    prompts = json.loads((GOLDEN / "prompts.json").read_text(encoding="utf-8"))["prompts"]
    if args.only:
        prompts = [p for p in prompts if p["mode"] == args.only]
    if args.limit:
        prompts = prompts[: args.limit]

    results = []
    for p in prompts:
        world_id = f"golden-{p['id']}"
        t0 = time.time()
        proc = subprocess.run(
            [sys.executable, str(HERE / "prompt_pipeline.py"),
             "--prompt", p["prompt"], "--id", world_id,
             "--mode", p["mode"], "--seed", args.seed],
            cwd=str(PROJECT), capture_output=True, text=True,
        )
        world = None
        try:
            world = json.loads(proc.stdout.strip().splitlines()[-1]).get("world")
        except (ValueError, IndexError):
            pass
        row = {
            "id": p["id"], "mode": p["mode"], "prompt": p["prompt"],
            "ok": proc.returncode == 0,
            "quality": world.get("quality") if world else "error",
            "consistencyPsnr": world.get("consistencyPsnr"),
            "holdoutPsnr": (world.get("steps", {}).get("splat") or {}).get("holdoutPsnr")
                            if world else None,
            "overlap": world.get("overlap") if world else None,
            "seconds": round(time.time() - t0, 1),
        }
        if not row["ok"]:
            row["error"] = (proc.stdout + proc.stderr)[-400:]
        results.append(row)
        print(json.dumps(row, ensure_ascii=False), flush=True)

    stamp = datetime.now().strftime("%Y%m%d-%H%M%S")
    report = {"stamp": stamp, "seed": args.seed, "results": results}
    (GOLDEN / f"report-{stamp}.json").write_text(
        json.dumps(report, ensure_ascii=False, indent=2), encoding="utf-8")

    lines = [
        "| id | mode | quality | 一致性PSNR | 留出PSNR | overlap | 秒 |",
        "|---|---|---|---|---|---|---|",
    ]
    for r in results:
        lines.append(
            f"| {r['id']} | {r['mode']} | {r['quality']} "
            f"| {r['consistencyPsnr'] if r['consistencyPsnr'] is not None else '-'} "
            f"| {r['holdoutPsnr'] if r['holdoutPsnr'] is not None else '-'} "
            f"| {r['overlap'] if r['overlap'] is not None else '-'} | {r['seconds']} |"
        )
    (GOLDEN / f"report-{stamp}.md").write_text("\n".join(lines) + "\n", encoding="utf-8")
    print(f"\nreport: data/golden/report-{stamp}.md", flush=True)
    return 0


if __name__ == "__main__":
    sys.exit(main())
