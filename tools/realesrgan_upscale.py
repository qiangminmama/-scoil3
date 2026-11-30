"""Real-ESRGAN x4plus upscaler for the splat pipeline (runs on the GPU host).

Self-contained RRDBNet (the official Real-ESRGAN generator, same state-dict keys),
so no basicsr/realesrgan package is needed. Weights: RealESRGAN_x4plus.pth.

Each square view is upscaled x4 and resampled to --size (default 512) so the 3DGS
trainer receives sharper, real-detail-hallucinated input at its training resolution.
"""
import argparse
import glob
import json
import os
import time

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
        out = self.rdb3(self.rdb2(self.rdb1(x)))
        return out * 0.2 + x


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


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--in-dir", required=True)
    ap.add_argument("--out-dir", required=True)
    ap.add_argument("--weights", default="/opt/wm/weights/realesrgan/RealESRGAN_x4plus.pth")
    ap.add_argument("--size", type=int, default=512)
    ap.add_argument("--blend", type=float, default=1.0,
                    help="weight of the Real-ESRGAN result vs bicubic (1.0 = pure SR; "
                         "0.7 keeps most of the sharpening with less grain)")
    args = ap.parse_args()

    os.makedirs(args.out_dir, exist_ok=True)
    t0 = time.time()
    model = RRDBNet()
    state = torch.load(args.weights, map_location="cpu")
    state = state.get("params_ema", state.get("params", state))
    model.load_state_dict(state, strict=True)
    model = model.half().cuda().eval()

    paths = sorted(glob.glob(os.path.join(args.in_dir, "*.png")))
    done = []
    with torch.inference_mode():
        for p in paths:
            img = np.asarray(Image.open(p).convert("RGB"), dtype=np.float32) / 255.0
            x = torch.from_numpy(img).permute(2, 0, 1)[None].half().cuda()
            y = model(x).clamp(0, 1)[0].permute(1, 2, 0).float().cpu().numpy()
            sr = Image.fromarray((y * 255.0 + 0.5).astype(np.uint8))
            sr = sr.resize((args.size, args.size), Image.LANCZOS)
            if args.blend < 1.0:
                src = Image.open(p).convert("RGB")
                base = src.resize((args.size, args.size), Image.BICUBIC)
                out = Image.blend(base, sr, args.blend)
            else:
                out = sr
            name = os.path.basename(p)
            out.save(os.path.join(args.out_dir, name))
            done.append(name)

    report = {
        "model": "RealESRGAN_x4plus",
        "views": len(done),
        "scale": 4,
        "outSize": [args.size, args.size],
        "vramPeakGB": round(torch.cuda.max_memory_allocated() / 1e9, 2),
        "seconds": round(time.time() - t0, 1),
    }
    print(json.dumps(report, ensure_ascii=False), flush=True)
    print("SR_DONE", flush=True)


if __name__ == "__main__":
    main()
