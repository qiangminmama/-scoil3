"""Measure face identity drift across a generated multi-view set.

Crops the head region of every frame (top slice of the non-white subject bbox),
embeds each crop with the locally cached CLIP ViT-H/14, and reports cosine
similarity against the first frame plus frame-to-frame similarity. It is a
screening signal for "the face became a different person", not a geometry check.

Usage (must run with the SEVA venv, which has torch/open_clip):
  .runtime\\seva\\venv\\Scripts\\python.exe tools\\seva\\face_identity.py data\\seva-views\\<run>
  ... --json out.json --crops face-crops.png
"""
from __future__ import annotations

import argparse
import json
from pathlib import Path

import numpy as np
from PIL import Image

ROOT = Path(__file__).resolve().parents[2]
BASE = ROOT / ".runtime" / "seva"
HF_CACHE = BASE / "hf" / "hub"
CLIP_CANDIDATES = [
    Path("/opt/wm/weights/seva/clip/open_clip_model.safetensors"),
    *sorted((HF_CACHE / "models--laion--CLIP-ViT-H-14-laion2B-s32B-b79K" / "snapshots").glob(
        "*/open_clip_model.safetensors")),
]
CLIP_FILE = next((p for p in CLIP_CANDIDATES if p.is_file()), None)
if CLIP_FILE is None:
    raise SystemExit("local CLIP weights not found (looked on A and in .runtime/seva/hf/hub)")


def frames(folder: Path) -> list[Path]:
    numbered = sorted((p for p in folder.glob("*.png") if p.stem.isdigit()), key=lambda p: int(p.stem))
    return numbered or sorted(folder.glob("frame-*.png"))


def head_crop(image: Image.Image) -> Image.Image:
    """Top slice of the subject bbox; robust to white studio backgrounds."""
    rgb = np.asarray(image.convert("RGB"))
    mask = (rgb.astype(np.int16).sum(axis=2) < 720)  # not near-white
    rows = np.where(mask.any(axis=1))[0]
    cols = np.where(mask.any(axis=0))[0]
    if len(rows) == 0 or len(cols) == 0:
        return image
    top, bottom = rows[0], rows[-1]
    height = bottom - top
    head_bottom = top + int(height * 0.24)
    pad = int((cols[-1] - cols[0]) * 0.18)
    box = (max(0, cols[0] - pad), max(0, top - pad), min(rgb.shape[1], cols[-1] + pad), head_bottom)
    return image.crop(box)


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("folder", type=Path)
    ap.add_argument("--json", type=Path)
    ap.add_argument("--crops", type=Path)
    ap.add_argument("--device", default="auto", choices=("auto", "cpu", "cuda"),
                    help="use cpu while the GPU is busy with a generation run")
    args = ap.parse_args()

    import open_clip
    import torch

    # safetensors' mmap path crashes on this Windows box for the 3.9 GB CLIP
    # checkpoint; the pread backend reads the same tensors without mmap.
    import safetensors.torch as st

    def _load_file_pread(filename, device="cpu", **kwargs):
        with st.safe_open(filename, framework="pt", device=device, backend="pread") as handle:
            return handle.get_tensors()

    st.load_file = _load_file_pread

    model, _, preprocess = open_clip.create_model_and_transforms(
        "ViT-H-14", pretrained=str(CLIP_FILE)
    )
    model.eval()
    device = "cuda" if torch.cuda.is_available() else "cpu"
    if args.device != "auto":
        device = args.device
    model.to(device)
    files = frames(args.folder)
    if len(files) < 3:
        raise SystemExit(f"need >=3 frames in {args.folder}")

    crops = []
    embeddings = []
    with torch.no_grad():
        for path in files:
            with Image.open(path) as image:
                crop = head_crop(image).resize((224, 224), Image.LANCZOS)
            crops.append(crop)
            tensor = preprocess(crop).unsqueeze(0).to(device)
            embedding = model.encode_image(tensor)
            embeddings.append(torch.nn.functional.normalize(embedding, dim=-1)[0])
    matrix = torch.stack(embeddings)
    anchor_sim = (matrix @ matrix[0]).tolist()
    adjacent_sim = (matrix[1:] * matrix[:-1]).sum(dim=-1).tolist()

    report = {
        "frames": len(files),
        "anchor_similarity_mean": round(float(np.mean(anchor_sim[1:])), 4),
        "anchor_similarity_min": round(float(np.min(anchor_sim[1:])), 4),
        "worst_anchor_frame": int(np.argmin(anchor_sim[1:]) + 1),
        "adjacent_similarity_mean": round(float(np.mean(adjacent_sim)), 4),
        "adjacent_similarity_min": round(float(np.min(adjacent_sim)), 4),
        "worst_adjacent_pair": int(np.argmin(adjacent_sim)),
        "anchor_similarity": [round(v, 4) for v in anchor_sim],
        "note": "CLIP head-crop similarity is a screening signal, not identity verification.",
    }
    print(json.dumps(report, indent=2))
    if args.json:
        args.json.write_text(json.dumps(report, indent=2), encoding="utf-8")
    if args.crops:
        tile = 160
        sheet = Image.new("RGB", (tile * 8, tile * ((len(crops) + 7) // 8)), (20, 20, 20))
        for index, crop in enumerate(crops):
            sheet.paste(crop.resize((tile, tile), Image.LANCZOS), ((index % 8) * tile, (index // 8) * tile))
        sheet.save(args.crops)


if __name__ == "__main__":
    main()
