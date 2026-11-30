"""Judge generated views by which real photo they depict, using SEVA's own CLIP on host A.

Pixel metrics (PSNR, SSIM) are useless on this kind of scene: two real photos
taken 14 degrees apart score like unrelated images because windows, bricks and
branches never line up. CLIP similarity does not need alignment, so for every
generated frame this asks "which real photo does this look most like?" and
measures how far that photo's bearing is from the camera that was requested.

Usage on A (GPU lock recommended, about a minute):
  /opt/wm/venv/bin/python clip_retrieval_a.py --gallery <dir> --bearings <json> \
      --run <label>=<frames dir> [--run ...] --out <json>

gallery: one square image per real photo, named after it. bearings: {photo: bearing
in degrees from the front reference}. Frames must be NNN.png in target order and
scene.json next to them lists the targets' bearings.
"""
import argparse
import json
import os
from pathlib import Path

import numpy as np
import torch
from PIL import Image

W = Path("/opt/wm/weights/seva")
os.environ["HF_HUB_OFFLINE"] = "1"

import open_clip  # noqa: E402

ap = argparse.ArgumentParser()
ap.add_argument("--gallery", required=True)
ap.add_argument("--bearings", required=True)
ap.add_argument("--scene", required=True, help="scene dir with selection.json")
ap.add_argument("--run", action="append", default=[])
ap.add_argument("--out", required=True)
args = ap.parse_args()

device = "cuda" if torch.cuda.is_available() else "cpu"
model, _, preprocess = open_clip.create_model_and_transforms(
    "ViT-H-14", pretrained=str(W / "clip" / "open_clip_model.safetensors"))
model = model.to(device).eval()


@torch.no_grad()
def embed(paths, batch=8):
    vectors = []
    for start in range(0, len(paths), batch):
        images = torch.stack([preprocess(Image.open(p).convert("RGB")) for p in paths[start:start + batch]])
        vectors.append(model.encode_image(images.to(device)).float().cpu())
    vectors = torch.cat(vectors).numpy()
    return vectors / np.linalg.norm(vectors, axis=1, keepdims=True)


def wrap(a):
    return (a + 180.0) % 360.0 - 180.0


gallery_paths = sorted([*Path(args.gallery).glob("*.jpg"), *Path(args.gallery).glob("*.png")])
gallery_names = [p.name.rsplit(".", 1)[0] for p in gallery_paths]
bearings = {k: float(v) for k, v in json.loads(Path(args.bearings).read_text()).items()}
gallery_bearing = np.array([bearings[n] for n in gallery_names])
gallery = embed(gallery_paths)

selection = json.loads((Path(args.scene) / "selection.json").read_text(encoding="utf-8"))
targets = selection["targets"]
report = {"gallery": len(gallery_names), "device": device, "runs": {}}
print(f"gallery: {len(gallery_names)} real photos on {device}")

for spec in args.run:
    label, directory = spec.split("=", 1)
    directory = Path(directory)
    frames = embed([directory / f"{k:03d}.png" for k in range(len(targets))])
    similarity = frames @ gallery.T  # (targets, gallery)
    views = []
    for k, target in enumerate(targets):
        requested = float(target["azimuth_deg"])
        order = np.argsort(-similarity[k])
        # The photo the target camera really shot is excluded: a generated view
        # must be judged against every other real photo, not against its own twin.
        own = gallery_names.index(Path(target["photo"]).stem)
        candidates = [i for i in order if i != own]
        top = candidates[0]
        views.append({
            "frame": k, "requested_deg": requested, "photo": target["photo"],
            "clip_own_photo": round(float(similarity[k, own]), 4),
            "best_match": gallery_names[top], "match_deg": round(float(gallery_bearing[top]), 1),
            "error_deg": round(float(wrap(gallery_bearing[top] - requested)), 1),
            "clip_best_match": round(float(similarity[k, top]), 4),
            "top5": [f"{gallery_names[i]}:{gallery_bearing[i]:+.0f}" for i in candidates[:5]],
        })
    errors = np.array([abs(v["error_deg"]) for v in views])
    summary = {
        "median_abs_bearing_error_deg": round(float(np.median(errors)), 1),
        "mean_abs_bearing_error_deg": round(float(errors.mean()), 1),
        "within_22_deg": int((errors <= 22.5).sum()),
        "within_45_deg": int((errors <= 45).sum()),
        "within_90_deg": int((errors <= 90).sum()),
        "views": len(views),
        "mean_clip_own_photo": round(float(np.mean([v["clip_own_photo"] for v in views])), 4),
    }
    for name, lo, hi in (("front (0-60)", 0, 60), ("sides (60-120)", 60, 120), ("back (120-180)", 120, 180)):
        subset = np.array([abs(v["error_deg"]) for v in views if lo < abs(v["requested_deg"]) <= hi])
        summary[name] = {"views": int(len(subset)), "median_abs_error_deg": round(float(np.median(subset)), 1) if len(subset) else None,
                         "within_45_deg": int((subset <= 45).sum())}
    report["runs"][label] = {"summary": summary, "views": views}
    print(label, json.dumps(summary))

Path(args.out).write_text(json.dumps(report, indent=1))
print("written", args.out)
