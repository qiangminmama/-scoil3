import json
from pathlib import Path
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import ezdxf
from ezdxf import units
from ezdxf.enums import TextEntityAlignment

OUT = Path(r"D:\AI\Scoil3\cad")
data = json.loads((OUT / "actual_contours.json").read_text(encoding="utf-8"))
mn, mx = data["horizontalBounds"]
w, h = mx[0] - mn[0], mx[1] - mn[1]
scale = 1000.0  # m -> mm
margin = 2.0
W, H = (w + 2 * margin) * scale, (h + 2 * margin) * scale
ox, oy = -mn[0] * scale + margin * scale, -mn[1] * scale + margin * scale

doc = ezdxf.new("R2010", setup=True)
doc.units = units.MM
doc.header["$INSUNITS"] = 4
for i, color in enumerate((2, 3, 4, 5, 6)):
    doc.layers.add(f"A-SECTION-{i}", color=color)
for name, color in (("A-FRAME", 7), ("A-TEXT", 7), ("A-DIMS", 4)):
    doc.layers.add(name, color=color)
msp = doc.modelspace()


def T(x, y, s, hgt=120, layer="A-TEXT", color=7):
    msp.add_text(s, dxfattribs={"height": hgt, "layer": layer, "color": color}).set_placement(
        (x, y), align=TextEntityAlignment.MIDDLE_CENTER)


for si, section in enumerate(data["sections"]):
    layer = f"A-SECTION-{si}"
    for path in section["paths"]:
        pts = [((x - mn[0] + margin) * scale, (y - mn[1] + margin) * scale) for x, y in path]
        if len(pts) >= 2:
            msp.add_lwpolyline(pts, close=False, dxfattribs={"layer": layer, "color": 2 + si})

# frame / title
msp.add_lwpolyline([(0, 0), (W, 0), (W, H), (0, H)], close=True,
                   dxfattribs={"layer": "A-FRAME", "color": 7})
T(W / 2, H - 500, "RECONSTRUCTED SITE TRACE - SECTION PLAN", 220, "A-TEXT", 7)
T(W / 2, H - 900, "SOURCE: remote mesh.glb  |  ACTUAL SECTION CONTOURS", 90, "A-TEXT", 4)
T(500, H - 500, "SCOIL3", 100, "A-TEXT", 7)
T(W - 1500, H - 500, "SK-02 / ACTUAL", 80, "A-TEXT", 7)
T(W / 2, -500, f"{w:.2f} m x {h:.2f} m", 90, "A-DIMS", 4)
T(W / 2, 300, "LEVELS: " + ", ".join(f"{s['z']:.2f}" for s in data["sections"]), 65, "A-TEXT", 7)

doc.saveas(OUT / "Scoil3_SK-02_ActualSections.dxf")

fig, ax = plt.subplots(figsize=(16, 10))
ax.set_aspect("equal")
ax.axis("off")
ax.set_xlim(0, W)
ax.set_ylim(-700, H + 500)
ax.add_patch(plt.Rectangle((0, 0), W, H, fill=False, edgecolor="#222", lw=1.2))
colors = ["#1f77b4", "#2ca02c", "#d62728", "#9467bd", "#ff7f0e"]
for si, section in enumerate(data["sections"]):
    for path in section["paths"]:
        xs = [(p[0] - mn[0] + margin) * scale for p in path]
        ys = [(p[1] - mn[1] + margin) * scale for p in path]
        ax.plot(xs, ys, color=colors[si], lw=0.7, alpha=0.9)
ax.text(W / 2, H - 500, "RECONSTRUCTED SITE TRACE - SECTION PLAN", ha="center", va="center",
        fontsize=17, weight="bold")
ax.text(W / 2, H - 900, "SOURCE: remote mesh.glb | ACTUAL SECTION CONTOURS", ha="center",
        va="center", fontsize=9, color="#b91c1c")
ax.text(500, H - 500, "SCOIL3", ha="left", va="center", fontsize=10, weight="bold")
ax.text(W - 500, H - 500, "SK-02 / ACTUAL", ha="right", va="center", fontsize=8)
ax.text(W / 2, -500, f"{w:.2f} m x {h:.2f} m", ha="center", va="center", fontsize=9)
for si, section in enumerate(data["sections"]):
    ax.plot([], [], color=colors[si], lw=2, label=f"Z {section['z']:.2f} m")
ax.legend(loc="lower left", fontsize=7, frameon=True)
fig.savefig(OUT / "Scoil3_SK-02_ActualSections.pdf", bbox_inches="tight", facecolor="white")
fig.savefig(OUT / "Scoil3_SK-02_ActualSections.png", dpi=180, bbox_inches="tight", facecolor="white")
print(OUT / "Scoil3_SK-02_ActualSections.dxf")
