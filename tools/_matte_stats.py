"""Quick statistics helper for studio-backdrop matting."""
import sys
from pathlib import Path

import numpy as np
from PIL import Image

path = Path(sys.argv[1] if len(sys.argv) > 1 else r"D:\AI\tmp\sv3d_obj\frame_00.png")
rgb = np.asarray(Image.open(path).convert("RGB"), dtype=np.float64) / 255.0
h, w, _ = rgb.shape
mx = rgb.max(axis=2)
mn = rgb.min(axis=2)
val = mx
sat = np.where(mx > 1e-6, (mx - mn) / np.maximum(mx, 1e-6), 0.0)

print("size", w, h)
for name, sl in [
    ("top strip", (slice(0, 12), slice(None))),
    ("bottom strip", (slice(h - 12, h), slice(None))),
    ("left strip", (slice(None), slice(0, 12))),
    ("right strip", (slice(None), slice(w - 12, w))),
    ("center", (slice(h // 2 - 40, h // 2 + 40), slice(w // 2 - 40, w // 2 + 40))),
]:
    v = val[sl]
    s = sat[sl]
    print(f"{name:14s} val mean={v.mean():.3f} p05={np.percentile(v, 5):.3f} "
          f"p95={np.percentile(v, 95):.3f} sat mean={s.mean():.3f} p95={np.percentile(s, 95):.3f}")

# row profile of "bright & low sat" fraction
bright = ((val > 0.80) & (sat < 0.10))
rows = bright.mean(axis=1)
cols = bright.mean(axis=0)
print("bright lowsat frac total", bright.mean().round(3))
for y in range(0, h, 32):
    print(f"row {y:3d} {rows[y]:.3f}")
print("cols")
for x in range(0, w, 48):
    print(f"col {x:3d} {cols[x]:.3f}")

# local texture (std over 3x3 via shifts)
pad = np.pad(val, 1, mode="edge")
stack = np.stack([pad[dy:dy + h, dx:dx + w] for dy in range(3) for dx in range(3)])
tex = stack.std(axis=0)
print("texture p50/p90/p99", np.percentile(tex, 50).round(4), np.percentile(tex, 90).round(4), np.percentile(tex, 99).round(4))
