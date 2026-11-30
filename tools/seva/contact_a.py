"""Build a contact sheet of a SEVA run's final frames on A. Usage: python contact_a.py <run_name>"""
import sys
from pathlib import Path

from PIL import Image

d = Path("/opt/wm/seva/runs") / sys.argv[1] / "out/img2trajvid_s-prob/scene/samples-rgb"
frames = sorted(d.glob("*.png"))
cols, tile = 7, 192
rows = (len(frames) + cols - 1) // cols
sheet = Image.new("RGB", (cols * tile, rows * tile), "white")
for i, f in enumerate(frames):
    im = Image.open(f).convert("RGB")
    im.thumbnail((tile, tile))
    sheet.paste(im, ((i % cols) * tile, (i // cols) * tile))
out = d.parent / "contact.jpg"
sheet.save(out, quality=88)
print(out, len(frames), "frames", Image.open(frames[0]).size)
