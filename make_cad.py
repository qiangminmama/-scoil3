from pathlib import Path
import math
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.patches import Rectangle, Polygon, Circle, FancyArrowPatch
import ezdxf
from ezdxf import units
from ezdxf.enums import TextEntityAlignment

OUT = Path(r"D:\AI\Scoil3\cad")
OUT.mkdir(parents=True, exist_ok=True)
W, H = 60000, 40000


def rect(msp, x, y, w, h, layer, color=7):
    msp.add_lwpolyline([(x, y), (x + w, y), (x + w, y + h), (x, y + h)],
                       close=True, dxfattribs={"layer": layer, "color": color})


def label(msp, x, y, text, height=900, layer="A-TEXT", color=7):
    msp.add_text(text, dxfattribs={"height": height, "layer": layer, "color": color}).set_placement(
        (x, y), align=TextEntityAlignment.MIDDLE_CENTER)


def dim_h(msp, x1, x2, y, text):
    msp.add_line((x1, y), (x2, y), dxfattribs={"layer": "A-DIMS"})
    for xx in (x1, x2):
        msp.add_line((xx, y - 700), (xx, y + 700), dxfattribs={"layer": "A-DIMS"})
    label(msp, (x1 + x2) / 2, y + 1100, text, 750, "A-DIMS")


def dim_v(msp, y1, y2, x, text):
    msp.add_line((x, y1), (x, y2), dxfattribs={"layer": "A-DIMS"})
    for yy in (y1, y2):
        msp.add_line((x - 700, yy), (x + 700, yy), dxfattribs={"layer": "A-DIMS"})
    label(msp, x - 1500, (y1 + y2) / 2, text, 750, "A-DIMS")


doc = ezdxf.new("R2010", setup=True)
doc.units = units.MM
doc.header["$INSUNITS"] = 4
doc.header["$MEASUREMENT"] = 1
for name, color in (("A-SITE", 7), ("A-BLDG", 5), ("A-YARD", 30), ("A-ROAD", 8),
                    ("A-ROCK", 33), ("A-CONTAINER", 2), ("A-TEXT", 7),
                    ("A-DIMS", 4), ("A-FRAME", 6)):
    doc.layers.add(name, color=color)

msp = doc.modelspace()
# site boundary
rect(msp, 0, 0, W, H, "A-SITE", 7)
# perimeter / fence
rect(msp, 1500, 1500, W - 3000, H - 3000, "A-FRAME", 6)

# main building (top-right)
rect(msp, 31000, 20500, 26000, 14500, "A-BLDG", 5)
msp.add_line((31000, 27750), (57000, 27750), dxfattribs={"layer": "A-BLDG", "color": 5})
label(msp, 44000, 29000, "MAIN WORKSHOP", 1100, "A-TEXT", 5)
label(msp, 44000, 26000, "28.0 x 14.5 m", 700, "A-TEXT", 5)
# workshop door
msp.add_line((31000, 23000), (31000, 25000), dxfattribs={"layer": "A-BLDG", "color": 3})
msp.add_line((30600, 23000), (31400, 23000), dxfattribs={"layer": "A-BLDG", "color": 3})
msp.add_line((30600, 25000), (31400, 25000), dxfattribs={"layer": "A-BLDG", "color": 3})

# container yard right
for i in range(5):
    x = 40000 + i * 3300
    rect(msp, x, 6000, 2800, 11000, "A-CONTAINER", 2)
    label(msp, x + 1400, 11500, "C-%02d" % (i + 1), 500, "A-TEXT", 2)
label(msp, 48000, 18500, "CONTAINER STORAGE", 900, "A-TEXT", 2)

# truck parking bottom-right
rect(msp, 36000, 2000, 19000, 3200, "A-ROAD", 8)
for i in range(5):
    x = 38000 + i * 3300
    msp.add_line((x, 2200), (x, 5000), dxfattribs={"layer": "A-ROAD", "color": 8})
label(msp, 45500, 3600, "TRUCK PARKING", 750, "A-TEXT", 8)

# rock stockpile left / center
poly = [(3000, 3000), (9000, 3000), (12000, 7000), (10500, 10500),
        (6000, 11500), (2500, 8500), (3000, 3000)]
msp.add_lwpolyline(poly, close=True, dxfattribs={"layer": "A-ROCK", "color": 33})
label(msp, 7000, 6500, "ROCK / AGGREGATE", 800, "A-TEXT", 33)
label(msp, 7000, 5200, "STOCKPILE", 800, "A-TEXT", 33)

# material laydown center
rect(msp, 15000, 7000, 15000, 9000, "A-YARD", 30)
label(msp, 22500, 12500, "MATERIAL LAYDOWN", 900, "A-TEXT", 30)
label(msp, 22500, 10800, "15.0 x 9.0 m", 650, "A-TEXT", 30)

# access road bottom
rect(msp, 1500, 1000, 33000, 4500, "A-ROAD", 8)
msp.add_line((1500, 3250), (34500, 3250), dxfattribs={"layer": "A-ROAD", "color": 7})
label(msp, 18000, 2200, "SITE ACCESS ROAD / 4.5 m", 700, "A-TEXT", 8)

# north arrow
x, y = 54000, 35000
msp.add_line((x, y), (x, y + 3000), dxfattribs={"layer": "A-SITE", "color": 7})
msp.add_lwpolyline([(x, y + 3000), (x - 500, y + 2000), (x + 500, y + 2000)],
                   close=True, dxfattribs={"layer": "A-SITE", "color": 7})
label(msp, x, y + 3800, "N", 900, "A-TEXT", 7)

# overall dimensions
dim_h(msp, 0, W, -1800, "60.00 m")
dim_v(msp, 0, H, -1800, "40.00 m")

# drawing header, outside the site boundary
msp.add_lwpolyline([(0, 40500), (W, 40500), (W, 45000), (0, 45000)],
                   close=True, dxfattribs={"layer": "A-FRAME", "color": 7})
label(msp, 30000, 43600, "INDUSTRIAL YARD - CONCEPT SITE PLAN", 1300, "A-TEXT", 7)
label(msp, 30000, 41800, "ALL DIMENSIONS ARE SCHEMATIC / VERIFY ON SITE", 650, "A-TEXT", 4)
label(msp, 3000, 41800, "SCOIL3", 750, "A-TEXT", 7)
label(msp, 54500, 41800, "SK-01 / 1:200 / REV A", 600, "A-TEXT", 7)

doc.saveas(OUT / "Scoil3_SK-01_SitePlan.dxf")

# PDF
fig, ax = plt.subplots(figsize=(16.54, 11.69))  # A3 landscape
ax.set_xlim(-3000, W + 3000)
ax.set_ylim(-3000, 46500)
ax.set_aspect("equal")
ax.axis("off")
ax.set_facecolor("white")

def p_rect(x, y, w, h, color, lw=1.2, fill=None):
    ax.add_patch(Rectangle((x, y), w, h, fill=fill is not None, facecolor=fill,
                           edgecolor=color, linewidth=lw))

def p_text(x, y, s, size=9, color="black", weight="normal", ha="center", rotation=0):
    ax.text(x, y, s, fontsize=size, color=color, ha=ha, va="center", weight=weight, rotation=rotation)

p_rect(0, 0, W, H, "#222222", 1.4)
p_rect(1500, 1500, W - 3000, H - 3000, "#666666", 1.0)
p_rect(31000, 20500, 26000, 14500, "#1f77b4", 1.8, "#dbeafe")
p_text(44000, 29000, "MAIN WORKSHOP", 14, "#1f4e79", "bold")
p_text(44000, 26000, "28.0 x 14.5 m", 10, "#1f4e79")
for i in range(5):
    x = 40000 + i * 3300
    p_rect(x, 6000, 2800, 11000, "#d62728", 1.4, "#fee2e2")
    p_text(x + 1400, 11500, "C-%02d" % (i + 1), 7, "#991b1b")
p_text(48000, 18500, "CONTAINER STORAGE", 10, "#991b1b", "bold")
p_rect(36000, 2000, 19000, 3200, "#555555", 1.2, "#e5e7eb")
for i in range(5):
    x = 38000 + i * 3300
    ax.plot([x, x], [2200, 5000], color="#555555", lw=0.8)
p_text(45500, 3600, "TRUCK PARKING", 9, "#374151")
ax.add_patch(Polygon(poly, closed=True, facecolor="#fef3c7", edgecolor="#d97706", linewidth=1.5))
p_text(7000, 6500, "ROCK / AGGREGATE", 9, "#92400e", "bold")
p_text(7000, 5200, "STOCKPILE", 9, "#92400e")
p_rect(15000, 7000, 15000, 9000, "#16a34a", 1.4, "#dcfce7")
p_text(22500, 12500, "MATERIAL LAYDOWN", 10, "#166534", "bold")
p_text(22500, 10800, "15.0 x 9.0 m", 8, "#166534")
p_rect(1500, 1000, 33000, 4500, "#6b7280", 1.0, "#f3f4f6")
ax.plot([1500, 34500], [3250, 3250], color="#6b7280", lw=0.8, ls="--")
p_text(18000, 2200, "SITE ACCESS ROAD / 4.5 m", 8, "#374151")

# dims
ax.annotate("", xy=(W, -1200), xytext=(0, -1200), arrowprops=dict(arrowstyle="<->", color="#111"))
p_text(W / 2, -2100, "60.00 m", 9)
ax.annotate("", xy=(-1200, H), xytext=(-1200, 0), arrowprops=dict(arrowstyle="<->", color="#111"))
p_text(-2300, H / 2, "40.00 m", 9, rotation=90)
# north
ax.annotate("", xy=(54000, 38000), xytext=(54000, 35000), arrowprops=dict(arrowstyle="-|>", color="black"))
p_text(54000, 38800, "N", 12, weight="bold")

# drawing header, outside the site boundary
p_rect(0, 40500, W, 4500, "#111", 1.2)
p_text(30000, 43600, "INDUSTRIAL YARD - CONCEPT SITE PLAN", 18, "#111", "bold")
p_text(30000, 41800, "ALL DIMENSIONS ARE SCHEMATIC / VERIFY ON SITE", 9, "#b91c1c")
p_text(3000, 41800, "SCOIL3", 9, "#111", "bold")
p_text(54500, 41800, "SK-01 / 1:200 / REV A", 7, "#111")

fig.savefig(OUT / "Scoil3_SK-01_SitePlan.pdf", bbox_inches="tight", facecolor="white")
fig.savefig(OUT / "Scoil3_SK-01_SitePlan.png", dpi=180, bbox_inches="tight", facecolor="white")
print(OUT / "Scoil3_SK-01_SitePlan.dxf")
print(OUT / "Scoil3_SK-01_SitePlan.pdf")
