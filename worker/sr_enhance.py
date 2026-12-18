"""Enhance/upscale baked base-colour and normal atlas textures in a GLB.

Runs the fine-tuned RRDBNet x4 generator tile-wise, then area-downsamples 2x:
  * base colour: box-downsample 2x first, SR x4, downsample 2x -> same size,
    sharper detail (effectively learned 2x super-resolution round-trip)
  * normal map: SR x4, downsample 2x -> 2x resolution, vectors renormalised

    python sr_enhance.py --mesh mesh.glb --base-model M --normal-model M

The GLB container is rewritten in place (only the two image buffer views change).
"""
from __future__ import annotations

import argparse
import io
import json
import os
import struct
import sys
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


def load_model(path: str, device: torch.device) -> RRDBNet:
    model = RRDBNet()
    state = torch.load(path, map_location="cpu")
    state = state.get("params_ema", state.get("params", state))
    model.load_state_dict(state, strict=True)
    return model.to(device).half().eval()


@torch.inference_mode()
def sr_x2(model: RRDBNet, image: Image.Image, device: torch.device,
          tile: int = 256, pad: int = 16, batch: int = 4) -> Image.Image:
    """x4 SR then 2x area downsample => 2x output with restored detail."""
    arr = np.asarray(image.convert("RGB"), dtype=np.float32) / 255.0
    h, w = arr.shape[:2]
    # Pad so tile grid aligns exactly; edge replicate avoids artificial borders.
    stride = tile - 2 * pad
    extra_h = (stride - h % stride) % stride
    extra_w = (stride - w % stride) % stride
    padded = np.pad(
        arr,
        ((pad, pad + extra_h), (pad, pad + extra_w), (0, 0)),
        mode="edge",
    )
    ph, pw = padded.shape[:2]
    out = np.zeros((h * 2, w * 2, 3), dtype=np.float32)
    coords = [(y, x) for y in range(0, ph - tile + 1, stride)
              for x in range(0, pw - tile + 1, stride)]
    for start in range(0, len(coords), batch):
        chunk = coords[start:start + batch]
        tiles = np.stack([padded[y:y + tile, x:x + tile] for y, x in chunk])
        tensor = torch.from_numpy(tiles).permute(0, 3, 1, 2).to(device).half()
        pred = model(tensor).float().clamp(0.0, 1.0)
        # Crop the padded border of the SR output. Layout: upscaled positions
        # [4*pad, 4*(tile-pad)] correspond to the valid tile interior.
        crop = pred[:, :, 4 * pad:4 * (tile - pad), 4 * pad:4 * (tile - pad)]
        down = F.interpolate(crop, scale_factor=0.5, mode="area")
        down_np = down.permute(0, 2, 3, 1).cpu().numpy()
        size = 2 * stride
        for index, (y, x) in enumerate(chunk):
            oy, ox = 2 * y, 2 * x
            ey, ex = min(oy + size, h * 2), min(ox + size, w * 2)
            out[oy:ey, ox:ex] = down_np[index, :ey - oy, :ex - ox]
    return Image.fromarray((out * 255.0 + 0.5).clip(0, 255).astype(np.uint8))


def renorm_normal_image(image: Image.Image) -> Image.Image:
    arr = np.asarray(image.convert("RGB"), dtype=np.float32) / 255.0
    vec = arr * 2.0 - 1.0
    # Tangent-space normals must face forward; SR can overshoot on sharp creases.
    vec[..., 2] = np.maximum(vec[..., 2], 0.02)
    norm = np.sqrt((vec * vec).sum(-1, keepdims=True))
    vec = vec / np.maximum(norm, 1e-6)
    out = (vec * 0.5 + 0.5).clip(0.0, 1.0)
    return Image.fromarray((out * 255.0 + 0.5).astype(np.uint8))


def apply_albedo_detail(base_img: Image.Image, normal_img: Image.Image, strength: float) -> Image.Image:
    """Blend luminance-derived micro relief from the base-colour atlas into the
    normal map. Keeps the baked tangent-space normals and adds fine PBR detail
    where the texture itself has crisp edges/high-frequency paint."""
    if strength <= 0:
        return normal_img
    from scipy.ndimage import gaussian_filter, sobel

    base = np.asarray(base_img.convert("RGB"), dtype=np.float32)
    lum = (base[..., 0] * 0.299 + base[..., 1] * 0.587 + base[..., 2] * 0.114) / 255.0
    detail_x = np.zeros(lum.shape, dtype=np.float32)
    detail_y = np.zeros(lum.shape, dtype=np.float32)
    for sigma, weight in ((1.0, 0.7), (4.0, 0.3)):
        smooth = gaussian_filter(lum, sigma=sigma, mode="nearest")
        gx = sobel(smooth, axis=1, mode="nearest") / 8.0
        gy = sobel(smooth, axis=0, mode="nearest") / 8.0
        mag = np.sqrt(gx * gx + gy * gy)
        sample = mag[::4, ::4]
        scale = float(np.percentile(sample, 92)) if sample.size else 0.0
        if scale <= 1e-6:
            continue
        detail_x -= gx * (weight / scale)
        detail_y += gy * (weight / scale)
    np.clip(detail_x, -1.0, 1.0, out=detail_x)
    np.clip(detail_y, -1.0, 1.0, out=detail_y)
    del base, lum

    arr = np.asarray(normal_img.convert("RGB"), dtype=np.float32) / 255.0 * 2.0 - 1.0
    arr[..., 0] += strength * detail_x
    arr[..., 1] += strength * detail_y
    arr[..., 2] = np.maximum(arr[..., 2], 0.02)
    norm = np.sqrt((arr * arr).sum(-1, keepdims=True))
    arr /= np.maximum(norm, 1e-6)
    out = (arr * 0.5 + 0.5).clip(0.0, 1.0)
    return Image.fromarray((out * 255.0 + 0.5).astype(np.uint8))


# ---------------------------------------------------------------- GLB I/O

def read_glb(path: Path) -> tuple[dict, bytes]:
    data = path.read_bytes()
    magic, version, _ = struct.unpack_from("<III", data, 0)
    if magic != 0x46546C67 or version != 2:
        raise ValueError("not a GLB v2")
    offset, doc, binary = 12, None, b""
    while offset + 8 <= len(data):
        length, kind = struct.unpack_from("<II", data, offset)
        body = data[offset + 8: offset + 8 + length]
        if kind == 0x4E4F534A:
            doc = json.loads(body.decode("utf-8"))
        elif kind == 0x004E4942:
            binary = body
        offset += 8 + length
    if doc is None:
        raise ValueError("GLB has no JSON chunk")
    return doc, binary


def split_views(doc: dict, binary: bytes) -> list[bytes]:
    views = []
    for view in doc["bufferViews"]:
        start = view.get("byteOffset", 0)
        views.append(binary[start:start + view["byteLength"]])
    return views


def write_glb(path: Path, doc: dict, binary: bytes, views: list[bytes]) -> None:
    buffer = bytearray()
    for view, blob in zip(doc["bufferViews"], views):
        while len(buffer) % 4:
            buffer.append(0)
        view["byteOffset"] = len(buffer)
        view["byteLength"] = len(blob)
        buffer.extend(blob)
    if doc.get("buffers"):
        doc["buffers"][0]["byteLength"] = len(buffer)
    raw = json.dumps(doc, separators=(",", ":")).encode("utf-8")
    raw += b" " * ((4 - len(raw) % 4) % 4)
    while len(buffer) % 4:
        buffer.append(0)
    total = 12 + 8 + len(raw) + 8 + len(buffer)
    tmp = path.with_suffix(path.suffix + ".sr")
    with tmp.open("wb") as handle:
        handle.write(struct.pack("<III", 0x46546C67, 2, total))
        handle.write(struct.pack("<II", len(raw), 0x4E4F534A))
        handle.write(raw)
        handle.write(struct.pack("<II", len(buffer), 0x004E4942))
        handle.write(bytes(buffer))
    tmp.replace(path)


SLOTS = {
    "base": ("pbrMetallicRoughness", "baseColorTexture"),
    "normal": (None, "normalTexture"),
}


def image_targets(doc: dict, slot: str) -> list[int]:
    group, key = SLOTS[slot]
    found: list[int] = []
    textures = doc.get("textures", [])
    images = doc.get("images", [])
    for material in doc.get("materials", []):
        holder = material.get(group, {}) if group else material
        if key not in holder:
            continue
        tex_index = holder[key].get("index", 0)
        if tex_index >= len(textures):
            continue
        image_index = textures[tex_index].get("source")
        if image_index is not None and image_index < len(images):
            if "bufferView" in images[image_index] and image_index not in found:
                found.append(image_index)
    return found


def png_bytes(image: Image.Image, compress_level: int = 4) -> bytes:
    buffer = io.BytesIO()
    image.save(buffer, format="PNG", compress_level=compress_level)
    return buffer.getvalue()


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--mesh", required=True)
    ap.add_argument("--base-model",
                    default=os.environ.get("SF_SR_BASE_MODEL", "/opt/wm-data/sr/models/base_x4_finetune.pth"))
    ap.add_argument("--normal-model",
                    default=os.environ.get("SF_SR_NORMAL_MODEL", "/opt/wm-data/sr/models/normal_x4_finetune.pth"))
    ap.add_argument("--no-base", action="store_true")
    ap.add_argument("--no-normal", action="store_true")
    ap.add_argument("--albedo-normal", type=float,
                    default=float(os.environ.get("SF_ALBEDO_NORMAL", "0.45")),
                    help="strength of luminance-derived micro normal detail (0 disables)")
    ap.add_argument("--tile", type=int, default=256)
    ap.add_argument("--pad", type=int, default=16)
    ap.add_argument("--batch", type=int, default=4)
    ap.add_argument("--detail-only", action="store_true",
                    help="skip SR models; only blend albedo micro detail into the existing normal map")
    args = ap.parse_args()

    mesh_path = Path(args.mesh)
    if not mesh_path.is_file():
        print("sr: missing mesh", mesh_path, flush=True)
        return 2
    t0 = time.time()
    doc, binary = read_glb(mesh_path)
    views = split_views(doc, binary)
    images = doc.get("images", [])
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    report: dict = {"mesh": str(mesh_path), "maps": {}}
    changed = False

    if args.detail_only:
        base_targets = image_targets(doc, "base")
        normal_targets = image_targets(doc, "normal")
        if not base_targets or not normal_targets:
            print("sr: detail-only needs both base and normal textures", flush=True)
            return 0
        base_src = Image.open(io.BytesIO(
            views[images[base_targets[0]]["bufferView"]])).convert("RGB")
        for image_index in normal_targets:
            blob = views[images[image_index]["bufferView"]]
            src = Image.open(io.BytesIO(blob)).convert("RGB")
            t1 = time.time()
            base_for_size = base_src
            if base_for_size.size != src.size:
                base_for_size = base_src.resize(src.size, Image.BILINEAR)
            enhanced = apply_albedo_detail(base_for_size, src, args.albedo_normal)
            new_blob = png_bytes(enhanced)
            views[images[image_index]["bufferView"]] = new_blob
            images[image_index]["mimeType"] = "image/png"
            changed = True
            report["maps"]["albedo_normal"] = {
                "image": image_index, "input": list(src.size),
                "before": len(blob), "after": len(new_blob),
                "seconds": round(time.time() - t1, 1),
            }
            print(f"sr: albedo detail {src.size} in {time.time()-t1:.1f}s", flush=True)
        if changed:
            write_glb(mesh_path, doc, binary, views)
        report["seconds"] = round(time.time() - t0, 1)
        report["bytes"] = mesh_path.stat().st_size
        print("SR_RESULT " + json.dumps(report, ensure_ascii=False), flush=True)
        return 0

    tasks = []
    if not args.no_base:
        tasks.append(("base", args.base_model))
    if not args.no_normal:
        tasks.append(("normal", args.normal_model))

    for slot, model_path in tasks:
        if not model_path or not Path(model_path).is_file():
            report["maps"][slot] = {"skipped": "model missing"}
            print(f"sr: {slot} model missing, skipping", flush=True)
            continue
        targets = image_targets(doc, slot)
        if not targets:
            report["maps"][slot] = {"skipped": "no texture"}
            continue
        model = load_model(model_path, device)
        for image_index in targets:
            blob = views[images[image_index]["bufferView"]]
            src = Image.open(io.BytesIO(blob)).convert("RGB")
            w, h = src.size
            t1 = time.time()
            if slot == "base":
                # Learn a 2x round-trip: 4096 -> 8192 texture detail at same size.
                lr = src.resize((max(1, w // 2), max(1, h // 2)), Image.BOX) if w >= 1024 else src
                enhanced = sr_x2(model, lr, device, args.tile, args.pad, args.batch)
                if enhanced.size != (w, h):
                    enhanced = enhanced.resize((w, h), Image.LANCZOS)
            else:
                enhanced = renorm_normal_image(sr_x2(model, src, device, args.tile, args.pad, args.batch))
                if args.albedo_normal > 0:
                    base_targets = image_targets(doc, "base")
                    if base_targets:
                        base_src = Image.open(io.BytesIO(
                            views[images[base_targets[0]]["bufferView"]])).convert("RGB")
                        if base_src.size != enhanced.size:
                            base_src = base_src.resize(enhanced.size, Image.BILINEAR)
                        enhanced = apply_albedo_detail(base_src, enhanced, args.albedo_normal)
            new_blob = png_bytes(enhanced)
            views[images[image_index]["bufferView"]] = new_blob
            images[image_index]["mimeType"] = "image/png"
            changed = True
            report["maps"][slot] = {
                "image": image_index,
                "input": [w, h],
                "output": list(enhanced.size),
                "before": len(blob),
                "after": len(new_blob),
                "seconds": round(time.time() - t1, 1),
            }
            print(f"sr: {slot} {w}x{h} -> {enhanced.size[0]}x{enhanced.size[1]} "
                  f"({len(blob)/1e6:.1f}MB -> {len(new_blob)/1e6:.1f}MB) "
                  f"in {time.time()-t1:.1f}s", flush=True)
        del model
        if device.type == "cuda":
            torch.cuda.empty_cache()

    if changed:
        write_glb(mesh_path, doc, binary, views)
    report["seconds"] = round(time.time() - t0, 1)
    report["bytes"] = mesh_path.stat().st_size
    print("SR_RESULT " + json.dumps(report, ensure_ascii=False), flush=True)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
