"""Fine-tune Real-ESRGAN x4plus on extracted PBR base-colour / normal atlas crops.

    python train_sr.py --task base --dataset /opt/wm-data/sr/dataset --out /opt/wm-data/sr/models/base_x4.pth

The network matches tools/realesrgan_upscale.py (official RRDBNet), so the
checkpoint can be loaded by worker/sr_upscale.py without extra packages.
"""
from __future__ import annotations

import argparse
import json
import math
import random
import time
from pathlib import Path

import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F
from PIL import Image


class ResidualDenseBlock(nn.Module):
    def __init__(self, num_feat=64, num_grow_ch=32):
        super().__init__()
        self.conv1 = nn.Conv2d(num_feat, num_grow_ch, 3, 1, 1)
        self.conv2 = nn.Conv2d(num_feat + num_grow_ch, num_grow_ch, 3, 1, 1)
        self.conv3 = nn.Conv2d(num_feat + 2 * num_grow_ch, num_grow_ch, 3, 1, 1)
        self.conv4 = nn.Conv2d(num_feat + 3 * num_grow_ch, num_grow_ch, 3, 1, 1)
        self.conv5 = nn.Conv2d(num_feat + 4 * num_grow_ch, num_feat, 3, 1, 1)
        self.lrelu = nn.LeakyReLU(negative_slope=0.2, inplace=True)

    def forward(self, x):
        x1 = self.lrelu(self.conv1(x))
        x2 = self.lrelu(self.conv2(torch.cat((x, x1), 1)))
        x3 = self.lrelu(self.conv3(torch.cat((x, x1, x2), 1)))
        x4 = self.lrelu(self.conv4(torch.cat((x, x1, x2, x3), 1)))
        x5 = self.conv5(torch.cat((x, x1, x2, x3, x4), 1))
        return x5 * 0.2 + x


class RRDB(nn.Module):
    def __init__(self, num_feat, num_grow_ch=32):
        super().__init__()
        self.rdb1 = ResidualDenseBlock(num_feat, num_grow_ch)
        self.rdb2 = ResidualDenseBlock(num_feat, num_grow_ch)
        self.rdb3 = ResidualDenseBlock(num_feat, num_grow_ch)

    def forward(self, x):
        return self.rdb3(self.rdb2(self.rdb1(x))) * 0.2 + x


class RRDBNet(nn.Module):
    def __init__(self, num_in_ch=3, num_out_ch=3, num_feat=64, num_block=23, num_grow_ch=32):
        super().__init__()
        self.conv_first = nn.Conv2d(num_in_ch, num_feat, 3, 1, 1)
        self.body = nn.Sequential(*[RRDB(num_feat, num_grow_ch) for _ in range(num_block)])
        self.conv_body = nn.Conv2d(num_feat, num_feat, 3, 1, 1)
        self.conv_up1 = nn.Conv2d(num_feat, num_feat, 3, 1, 1)
        self.conv_up2 = nn.Conv2d(num_feat, num_feat, 3, 1, 1)
        self.conv_hr = nn.Conv2d(num_feat, num_feat, 3, 1, 1)
        self.conv_last = nn.Conv2d(num_feat, num_out_ch, 3, 1, 1)
        self.lrelu = nn.LeakyReLU(negative_slope=0.2, inplace=True)

    def forward(self, x):
        feat = self.conv_first(x)
        feat = feat + self.conv_body(self.body(feat))
        feat = self.lrelu(self.conv_up1(F.interpolate(feat, scale_factor=2, mode="nearest")))
        feat = self.lrelu(self.conv_up2(F.interpolate(feat, scale_factor=2, mode="nearest")))
        return self.conv_last(self.lrelu(self.conv_hr(feat)))


class VGGPerceptual(nn.Module):
    """Frozen VGG19 feature extractor for perceptual SR loss (3 ReLU stages)."""

    def __init__(self, weights_path: str):
        super().__init__()
        import torchvision

        vgg = torchvision.models.vgg19(weights=None)
        state = torch.load(weights_path, map_location="cpu")
        if "state_dict" in state:
            state = state["state_dict"]
        vgg.load_state_dict(state)
        feats = vgg.features
        self.s1 = nn.Sequential(*[feats[i] for i in range(0, 4)])
        self.s2 = nn.Sequential(*[feats[i] for i in range(4, 9)])
        self.s3 = nn.Sequential(*[feats[i] for i in range(9, 14)])
        for param in self.parameters():
            param.requires_grad_(False)
        self.eval()

    def train(self, mode: bool = True):
        # Keep the frozen feature extractor in eval (no BN updates).
        return super().train(False)

    def forward(self, x: torch.Tensor) -> list[torch.Tensor]:
        x = (x - 0.5) / 0.5
        h1 = self.s1(x)
        h2 = self.s2(h1)
        h3 = self.s3(h2)
        return [h1, h2, h3]


def perceptual_loss(vgg: VGGPerceptual, pred: torch.Tensor, hr: torch.Tensor) -> torch.Tensor:
    total = 0.0
    for a, b in zip(vgg(pred), vgg(hr)):
        total = total + F.l1_loss(a, b)
    return total / 3.0


def renorm_normals(t: torch.Tensor) -> torch.Tensor:
    n = t * 2.0 - 1.0
    n = F.normalize(n, dim=1, eps=1e-6)
    return (n * 0.5 + 0.5).clamp(0.0, 1.0)


def degrade(hr: torch.Tensor, task: str, scale: int = 4) -> torch.Tensor:
    h, w = hr.shape[-2], hr.shape[-1]
    lr = F.interpolate(hr.unsqueeze(0), size=(max(1, h // scale), max(1, w // scale)),
                       mode="bicubic", align_corners=False, antialias=True).clamp(0.0, 1.0)
    if task == "normal":
        lr = renorm_normals(lr)
    return lr[0]


def load_images(task: str, dataset: Path, min_std: float, max_images: int) -> list[tuple[str, np.ndarray]]:
    manifest = json.loads((dataset / "manifest.json").read_text(encoding="utf-8"))
    items = [m for m in manifest if m["task"] == task]
    images: list[tuple[str, np.ndarray]] = []
    for item in items:
        name = Path(item["file"]).name
        try:
            img = Image.open(item["file"]).convert("RGB")
            arr = np.asarray(img, dtype=np.uint8)
        except Exception as exc:
            print(f"skip {name}: {exc}", flush=True)
            continue
        mean = float(arr.mean())
        # Decode a small sample for a cheap variance filter.
        sample = arr[:: max(1, arr.shape[0] // 128), :: max(1, arr.shape[1] // 128)]
        std = float(sample.std())
        if task == "base" and (mean < 10 or std < 4):
            print(f"skip flat/dark base {name} mean={mean:.1f} std={std:.1f}", flush=True)
            continue
        if task == "normal":
            blue_mean = float(sample[..., 2].mean())
            rg_std = float(sample[..., :2].std())
            if blue_mean < 120 or rg_std < 0.5:
                print(f"skip non-normal {name} blue={blue_mean:.1f} rg_std={rg_std:.1f}", flush=True)
                continue
        images.append((name, arr))
        if max_images and len(images) >= max_images:
            break
    return images


def split_val(images: list[tuple[str, np.ndarray]]) -> tuple[list, list]:
    train, val = [], []
    for index, item in enumerate(images):
        # Deterministic ~18% holdout; never leave validation empty.
        if len(images) >= 3 and index % 6 == 5:
            val.append(item)
        else:
            train.append(item)
    if not val and len(images) > 1:
        val = [train.pop()]
    return train, val


def sample_patch(img: np.ndarray, crop: int, task: str, rng: np.random.Generator,
                 require_detail: bool = True) -> np.ndarray:
    h, w = img.shape[:2]
    if h < crop or w < crop:
        img = np.asarray(Image.fromarray(img).resize((max(w, crop), max(h, crop))), dtype=np.uint8)
        h, w = img.shape[:2]
    fallback = None
    for _ in range(12):
        y = int(rng.integers(0, h - crop + 1))
        x = int(rng.integers(0, w - crop + 1))
        patch = img[y:y + crop, x:x + crop]
        if fallback is None:
            fallback = patch
        if not require_detail:
            return patch
        if task == "base":
            if patch.mean() > 8 and patch.std() > 5:
                return patch
        else:
            if patch.std() > 3.0:
                return patch
    return fallback


def augment(patch: np.ndarray, rng: np.random.Generator) -> np.ndarray:
    if rng.random() < 0.5:
        patch = patch[:, ::-1]
    if rng.random() < 0.5:
        patch = patch[::-1, :]
    if rng.random() < 0.5:
        patch = np.rot90(patch, 2)
    return np.ascontiguousarray(patch)


def to_tensor(patch: np.ndarray) -> torch.Tensor:
    return torch.from_numpy(patch.astype(np.float32) / 255.0).permute(2, 0, 1)


@torch.inference_mode()
def evaluate(model: nn.Module, val: list[tuple[str, np.ndarray]], task: str,
             crop: int, device: torch.device) -> dict:
    if not val:
        return {"psnr": 0.0, "l1": 0.0, "angle": 0.0}
    rng = np.random.default_rng(1234)
    psnrs, l1s, angles = [], [], []
    model.eval()
    for _, img in val:
        for _ in range(3):
            hr_np = sample_patch(img, crop, task, rng, require_detail=False)
            hr = to_tensor(hr_np).unsqueeze(0).to(device)
            lr = degrade(hr[0], task).unsqueeze(0).to(device)
            with torch.autocast("cuda", dtype=torch.bfloat16):
                pred = model(lr).float().clamp(0.0, 1.0)
            diff = (pred - hr).abs().mean().item()
            mse = ((pred - hr) ** 2).mean().item()
            psnr = 10.0 * math.log10(1.0 / max(mse, 1e-10))
            psnrs.append(psnr)
            l1s.append(diff)
            if task == "normal":
                a = F.normalize(pred * 2 - 1, dim=1, eps=1e-6)
                b = F.normalize(hr * 2 - 1, dim=1, eps=1e-6)
                cos = (a * b).sum(1).clamp(-1.0, 1.0)
                angles.append(float(torch.rad2deg(torch.acos(cos)).mean().item()))
    model.train()
    return {
        "psnr": round(float(np.mean(psnrs)), 3),
        "l1": round(float(np.mean(l1s)), 5),
        "angle": round(float(np.mean(angles)), 3) if angles else 0.0,
    }


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--task", choices=["base", "normal"], default="base")
    ap.add_argument("--dataset", default="/opt/wm-data/sr/dataset")
    ap.add_argument("--weights", default="/root/RealESRGAN_x4plus.pth")
    ap.add_argument("--out", default="")
    ap.add_argument("--steps", type=int, default=600)
    ap.add_argument("--batch", type=int, default=2)
    ap.add_argument("--crop", type=int, default=256, help="HR patch size (LR = crop/4)")
    ap.add_argument("--lr", type=float, default=1e-4)
    ap.add_argument("--val-every", type=int, default=100)
    ap.add_argument("--log-every", type=int, default=20)
    ap.add_argument("--max-images", type=int, default=40)
    ap.add_argument("--seed", type=int, default=42)
    ap.add_argument("--perceptual", type=float, default=0.0,
                    help="VGG19 perceptual loss weight for base-colour training")
    ap.add_argument("--vgg-weights", default="/opt/wm-data/vgg19.pth")
    args = ap.parse_args()

    random.seed(args.seed)
    np.random.seed(args.seed)
    torch.manual_seed(args.seed)
    device = torch.device("cuda")
    out_path = Path(args.out or f"/opt/wm-data/sr/models/{args.task}_x4.pth")
    out_path.parent.mkdir(parents=True, exist_ok=True)
    log_path = out_path.with_suffix(".log")
    log_file = log_path.open("a", encoding="utf-8", buffering=1)

    def log(message: str) -> None:
        line = f"{time.strftime('%H:%M:%S')} {message}"
        print(line, flush=True)
        log_file.write(line + "\n")

    log(f"task={args.task} loading images from {args.dataset}")
    images = load_images(args.task, Path(args.dataset), min_std=4, max_images=args.max_images)
    train, val = split_val(images)
    log(f"images={len(images)} train={len(train)} val={len(val)} val_names={[v[0] for v in val]}")

    model = RRDBNet().to(device)
    state = torch.load(args.weights, map_location="cpu")
    state = state.get("params_ema", state.get("params", state))
    model.load_state_dict(state, strict=True)
    model.train()
    start_eval = evaluate(model, val, args.task, args.crop, device)
    log(f"pretrained eval {json.dumps(start_eval)}")

    optimizer = torch.optim.AdamW(model.parameters(), lr=args.lr, betas=(0.9, 0.99), weight_decay=0.0)
    scheduler = torch.optim.lr_scheduler.CosineAnnealingLR(optimizer, T_max=args.steps, eta_min=args.lr * 0.1)
    vgg = None
    if args.task == "base" and args.perceptual > 0 and Path(args.vgg_weights).is_file():
        try:
            vgg = VGGPerceptual(args.vgg_weights).to(device)
            log(f"perceptual loss enabled weight={args.perceptual}")
        except Exception as exc:
            log(f"perceptual loss unavailable: {exc}")
    rng = np.random.default_rng(args.seed)
    best_metric = -1e9
    best_eval = start_eval
    report = {"task": args.task, "start": start_eval, "history": [], "best": None}
    started = time.time()
    running = 0.0
    for step in range(1, args.steps + 1):
        batch_hr = []
        for _ in range(args.batch):
            name, img = train[int(rng.integers(0, len(train)))]
            patch = augment(sample_patch(img, args.crop, args.task, rng), rng)
            batch_hr.append(to_tensor(patch))
        hr = torch.stack(batch_hr).to(device)
        lr_batch = torch.stack([degrade(hr[i], args.task) for i in range(hr.shape[0])]).to(device)
        optimizer.zero_grad(set_to_none=True)
        with torch.autocast("cuda", dtype=torch.bfloat16):
            pred = model(lr_batch).float()
            if args.task == "normal":
                l1 = (pred.clamp(0, 1) - hr).abs().mean()
                na = F.normalize(pred * 2 - 1, dim=1, eps=1e-6)
                nb = F.normalize(hr * 2 - 1, dim=1, eps=1e-6)
                angle = (1.0 - (na * nb).sum(1).clamp(-1, 1)).mean()
                loss = angle + 0.35 * l1
            else:
                l1 = (pred - hr).abs().mean()
                gx = (pred[:, :, :, 1:] - pred[:, :, :, :-1]).abs().mean()
                gy = (pred[:, :, 1:, :] - pred[:, :, :-1, :]).abs().mean()
                gx_h = (hr[:, :, :, 1:] - hr[:, :, :, :-1]).abs().mean()
                gy_h = (hr[:, :, 1:, :] - hr[:, :, :-1, :]).abs().mean()
                loss = l1 + 0.15 * ((gx - gx_h).abs() + (gy - gy_h).abs())
                if vgg is not None:
                    loss = loss + args.perceptual * perceptual_loss(vgg, pred.clamp(0, 1), hr)
        loss.backward()
        torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
        optimizer.step()
        scheduler.step()
        running += float(loss.item())
        if step % args.log_every == 0 or step == 1:
            elapsed = time.time() - started
            log(f"step {step}/{args.steps} loss={running / (args.log_every if step > 1 else 1):.4f} "
                f"lr={scheduler.get_last_lr()[0]:.2e} elapsed={elapsed:.1f}s "
                f"mem={torch.cuda.max_memory_allocated() / 1e9:.2f}GB")
            running = 0.0
        if step % args.val_every == 0 or step == args.steps:
            metrics = evaluate(model, val, args.task, args.crop, device)
            report["history"].append({"step": step, **metrics})
            log(f"val step {step}: {json.dumps(metrics)}")
            metric = metrics["psnr"] - (metrics["angle"] * 0.5 if args.task == "normal" else 0.0)
            if metric > best_metric:
                best_metric = metric
                best_eval = metrics
                torch.save({"params": {k: v.cpu().half() if v.is_floating_point() else v
                                       for k, v in model.state_dict().items()},
                            "task": args.task, "step": step, "metrics": metrics},
                           out_path)
                log(f"saved best checkpoint {out_path} ({out_path.stat().st_size / 1e6:.1f} MB)")
    report["best"] = best_eval
    report["seconds"] = round(time.time() - started, 1)
    out_path.with_suffix(".json").write_text(json.dumps(report, indent=2), encoding="utf-8")
    log(f"done in {report['seconds']}s best={json.dumps(best_eval)}")


if __name__ == "__main__":
    main()
