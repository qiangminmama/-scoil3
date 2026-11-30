"""Generate a scene anchor and run the installed LucidDreamer CLI on a GPU worker."""
import argparse
import json
import subprocess
import sys
from pathlib import Path

HERE = Path(__file__).resolve().parent


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--prompt", required=True)
    parser.add_argument("--out", type=Path, required=True)
    parser.add_argument("--luciddreamer", type=Path, required=True, help="LucidDreamer checkout")
    parser.add_argument("--dreamer-python", type=Path, required=True)
    parser.add_argument("--anchor", type=Path, help="Reuse an approved anchor instead of generating one")
    parser.add_argument("--anchor-model", default="/opt/wm/weights/sdxl-turbo")
    parser.add_argument("--trajectory", choices=("lookaround", "lookdown", "rotate360"),
                        default="lookaround")
    parser.add_argument("--seed", type=int, default=42)
    args = parser.parse_args()
    if not args.prompt.strip():
        parser.error("prompt is empty")
    repo = args.luciddreamer.resolve()
    cli = repo / "run.py"
    python = args.dreamer_python.resolve()
    if not cli.is_file() or not python.is_file():
        parser.error("LucidDreamer run.py or its Python environment was not found")
    out = args.out.resolve()
    anchor = args.anchor.resolve() if args.anchor else out / "anchor.png"
    if args.anchor and not anchor.is_file():
        parser.error("Anchor image was not found")
    out.mkdir(parents=True)
    if not args.anchor:
        subprocess.run([sys.executable, str(HERE / "gen_hero.py"), "--prompt", args.prompt,
                        "--style", "scene", "--model", args.anchor_model, "--seed", str(args.seed),
                        "--out", str(anchor)], check=True)
    with (out / "generation.log").open("wb") as log:
        subprocess.run([str(python), str(cli), "--image", str(anchor), "--text", args.prompt.strip(),
                        "--campath_gen", args.trajectory, "--seed", str(args.seed),
                        "--save_dir", str(out)], cwd=repo, stdout=log, stderr=subprocess.STDOUT,
                       check=True)
    splat = out / "gsplat.ply"
    if not splat.is_file() or splat.stat().st_size == 0:
        raise RuntimeError(f"LucidDreamer did not produce a PLY. See {out / 'generation.log'}")
    manifest = {"backend": "LucidDreamer", "prompt": args.prompt, "trajectory": args.trajectory,
                "seed": args.seed, "files": [splat.name], "qualityStatus": "needs_review"}
    (out / "generation.json").write_text(json.dumps(manifest, ensure_ascii=False, indent=2),
                                         encoding="utf-8")


if __name__ == "__main__":
    main()
