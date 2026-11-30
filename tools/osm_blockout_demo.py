"""OSM -> real-scale blockout city block (PCG stage 1 demo, no AI, no GPU).

What it does
  1. Gets roads and buildings for a lat/lon bounding box from Overpass
     (or reads a saved Overpass JSON with --osm, for offline runs).
  2. Projects lat/lon to local metres (equirectangular around the box centre).
  3. Roads: centre lines buffered by lanes * 3.5 m.  Lane count comes from the
     `lanes` tag, else a per-class default.  Road surface 0.05 m, coloured by
     class.  Sidewalks: a 2.5 m ring around the road surface, 0.15 m high.
  4. Buildings: footprints extruded to height = levels * 3.2 m, else the
     height tag, else 9 m.  Tint is picked deterministically from the footprint
     centroid so neighbours differ without any randomness.
  5. Writes a GLB (colour groups by material) and a JSON report.

What it does NOT do
  * No terrain (DEM), no facade grammar, no textures, no props, no collision.
  * Heights missing from OSM are guessed (9 m); the report counts them.
  * Output is a blockout for layout checks, not a shippable asset.

Usage
  python tools/osm_blockout_demo.py --osm tools/samples/miami_block.json \
      --bbox 25.7800 -80.1410 25.7850 -80.1340 --out out/miami_block
"""
import argparse
import json
import math
from pathlib import Path

import numpy as np
import requests
import trimesh
from PIL import Image
from shapely.geometry import LineString, Polygon
from trimesh.visual import TextureVisuals
from trimesh.visual.material import PBRMaterial
from shapely.ops import unary_union

OVERPASS = [
    "https://overpass-api.de/api/interpreter",
    "https://overpass.kumi.systems/api/interpreter",
    "https://lz4.overpass-api.de/api/interpreter",
]
LEVEL_M = 3.2
DEFAULT_H = 9.0
MIN_BUILDING_H = 3.0
LANE_M = 3.5
ROAD_SURFACE_M = 0.05
SIDEWALK_M = 0.15
SIDEWALK_W = 2.5
ROAD_TYPES = "primary|secondary|tertiary|residential|service"

# lanes per class when the OSM `lanes` tag is missing
DEFAULT_LANES = {"primary": 4, "secondary": 3, "tertiary": 2, "residential": 2, "service": 1}
# RGBA per road class
ROAD_COLOURS = {
    "primary": [58, 60, 66, 255],
    "secondary": [66, 68, 74, 255],
    "tertiary": [72, 74, 80, 255],
    "residential": [84, 86, 92, 255],
    "service": [96, 98, 104, 255],
}
SIDEWALK_COLOUR = [168, 166, 160, 255]
# warm/cool plaster and stone tints; index picked by a stable hash
BUILDING_PALETTE = [
    [196, 186, 172, 255],
    [182, 176, 168, 255],
    [212, 200, 180, 255],
    [170, 168, 170, 255],
    [188, 178, 160, 255],
]


def fetch_overpass(s, w, n, e):
    q = (f'[out:json][timeout:60];('
         f'way["highway"~"^({ROAD_TYPES})$"]({s},{w},{n},{e});'
         f'way["building"]({s},{w},{n},{e}););out geom;')
    last = None
    for url in OVERPASS:
        try:
            r = requests.post(url, data={"data": q}, timeout=90)
            r.raise_for_status()
            return r.json()
        except Exception as exc:  # try the next mirror
            last = exc
    raise SystemExit(f"all Overpass mirrors failed, last error: {last}")


def parse_height(tags):
    """Return metres from building:levels or height, or None when unusable."""
    try:
        if "building:levels" in tags:
            return float(str(tags["building:levels"]).split(";")[0]) * LEVEL_M
        if "height" in tags:
            return float(str(tags["height"]).split()[0].replace(",", "."))
    except ValueError:
        return None
    return None


def parse_lanes(tags):
    try:
        return max(int(str(tags["lanes"]).split(";")[0]), 1)
    except (KeyError, ValueError):
        return None


def to_metres(lat, lon, lat0, lon0):
    R = 6371000.0
    x = math.radians(lon - lon0) * R * math.cos(math.radians(lat0))
    y = math.radians(lat - lat0) * R
    return x, y


def tint_index(poly, n):
    """Stable palette index from the footprint centroid (no randomness)."""
    c = poly.centroid
    return int(abs(round(c.x * 10) * 31 + round(c.y * 10)) % n)


def variant_index(poly, n):
    """Stable facade variant from the centroid, decorrelated from the tint."""
    c = poly.centroid
    return int(abs(round(c.x * 10) * 17 + round(c.y * 10) * 53) % n)


def build(data, bbox):
    s, w, n, e = bbox
    lat0, lon0 = (s + n) / 2, (w + e) / 2
    roads = {}  # road class -> list of polygons
    buildings = []  # (polygon, height_m)
    stats = {"roads": 0, "road_classes": {}, "buildings": 0,
             "buildings_height_guessed": 0, "buildings_height_clamped": 0}
    for el in data.get("elements", []):
        if el.get("type") != "way" or "geometry" not in el:
            continue
        pts = [to_metres(p["lat"], p["lon"], lat0, lon0) for p in el["geometry"]]
        tags = el.get("tags", {})
        if "highway" in tags and len(pts) >= 2:
            cls = tags["highway"] if tags["highway"] in DEFAULT_LANES else "service"
            lanes = parse_lanes(tags) or DEFAULT_LANES[cls]
            poly = LineString(pts).buffer(lanes * LANE_M / 2, cap_style=2, join_style=2)
            if not poly.is_empty:
                roads.setdefault(cls, []).append(poly)
                stats["roads"] += 1
                stats["road_classes"][cls] = stats["road_classes"].get(cls, 0) + 1
        elif "building" in tags and len(pts) >= 3:
            poly = Polygon(pts)
            if not poly.is_valid:
                poly = poly.buffer(0)
            if poly.is_empty:
                continue
            h = parse_height(tags)
            if h is None:
                h = DEFAULT_H
                stats["buildings_height_guessed"] += 1
            elif h < MIN_BUILDING_H:
                h = MIN_BUILDING_H
                stats["buildings_height_clamped"] += 1
            buildings.append((poly, h))
            stats["buildings"] += 1
    return roads, buildings, stats


def extrude_all(polys_heights):
    meshes = []
    for poly, h in polys_heights:
        geoms = [poly] if poly.geom_type == "Polygon" else list(poly.geoms)
        for g in geoms:
            if g.is_empty or g.area < 1.0:
                continue
            meshes.append(trimesh.creation.extrude_polygon(g, h))
    return meshes


BAY_M = 3.0
FLOOR_M = 3.2


GLASS_STYLES = [
    (40, 58, 74),    # dim blue glass
    (58, 62, 70),    # grey glass
    (92, 74, 48),    # warm lit interior
    (34, 48, 60),    # deep blue, night
    (70, 84, 96),    # reflective glass
    (110, 96, 64),   # lit, warmer
]


def facade_texture(variant, size=256):
    """One repeating facade tile: 3 m bay, one floor, a window per bay.

    Each variant changes the glass colour, so neighbouring buildings differ.
    """
    glass = GLASS_STYLES[variant % len(GLASS_STYLES)]
    img = Image.new("RGB", (size, size), (206, 200, 190))
    px = img.load()
    for y in range(size):
        for x in range(size):
            if x < 4 or y < 4 or x >= size - 4 or y >= size - 4:
                px[x, y] = (150, 146, 140)  # slab / pier edge
    x0, x1 = int(size * 0.25), int(size * 0.75)
    y0, y1 = int(size * 0.28), int(size * 0.80)
    for y in range(y0, y1):
        for x in range(x0, x1):
            pane = glass
            if (x + y) % 17 == 0:
                pane = tuple(min(255, c + 18) for c in glass)  # reflection streak
            if x < x0 + 3 or x >= x1 - 3 or y < y0 + 3 or y >= y1 - 3:
                pane = (232, 228, 220)  # window frame
            px[x, y] = pane
    return img


N_FACADE_VARIANTS = len(GLASS_STYLES)


def tileable_noise(size, seed, sigma):
    """Gaussian-filtered noise that wraps at the edges, so the tile repeats cleanly."""
    from scipy.ndimage import gaussian_filter
    rng = np.random.default_rng(seed)
    n = gaussian_filter(rng.normal(0.0, 1.0, (size, size)), sigma=sigma, mode="wrap")
    return (n - n.mean()) / (n.std() + 1e-9)


def surface_texture(kind, size=512):
    """Procedural tileable textures for ground and roofs (no external assets)."""
    if kind == "asphalt":
        base = np.array([62, 64, 68], dtype=np.float64)
        grain = tileable_noise(size, 11, 1.0) * 9 + tileable_noise(size, 12, 4.0) * 5
        arr = base[None, None, :] + grain[..., None]
        speck = np.random.default_rng(13).random((size, size)) > 0.996
        arr[speck] = [150, 150, 146]
    elif kind == "concrete":
        base = np.array([170, 168, 162], dtype=np.float64)
        grain = tileable_noise(size, 21, 1.5) * 6
        arr = base[None, None, :] + grain[..., None]
        joint = np.zeros((size, size), dtype=bool)
        joint[:, :3] = True
        joint[:3, :] = True
        joint[size // 2 - 1: size // 2 + 2, :] = True
        arr[joint] = [128, 126, 122]
    elif kind == "roof":
        base = np.array([118, 114, 110], dtype=np.float64)
        grain = tileable_noise(size, 31, 0.8) * 14
        arr = base[None, None, :] + grain[..., None]
        pebbles = np.random.default_rng(32).random((size, size)) > 0.985
        arr[pebbles] = [176, 170, 162]
    else:
        raise ValueError(kind)
    return Image.fromarray(np.clip(arr, 0, 255).astype(np.uint8))


def planar_uv(mesh, tile_m):
    """Top-down UV from pre-rotation XY, one texture tile per tile_m metres."""
    v = mesh.vertices[:, :2] / tile_m
    return v


def wall_uv(mesh):
    """Per-vertex UV for an unmerged wall mesh: u along the wall, v = height."""
    uv = np.zeros((len(mesh.vertices), 2))
    for fi, tri in enumerate(mesh.faces):
        pts = mesh.vertices[tri]
        edges = [(0, 1), (1, 2), (2, 0)]
        horiz = [(np.linalg.norm(pts[j][:2] - pts[i][:2]), i, j) for i, j in edges]
        L, i, j = max(horiz)
        if L < 1e-6:
            continue
        a, b = pts[i], pts[j]
        if (a[0], a[1]) > (b[0], b[1]):
            a, b = b, a
        t = (b[:2] - a[:2]) / L
        for k, p in enumerate(pts):
            u = float(np.dot(p[:2] - a[:2], t)) / BAY_M
            v = float(p[2]) / FLOOR_M
            uv[tri[k]] = (u, v)
    return uv


def building_parts(polys_heights):
    """Split extruded buildings into textured walls and flat-coloured roofs."""
    walls, roofs = [], []
    for poly, h in polys_heights:
        geoms = [poly] if poly.geom_type == "Polygon" else list(poly.geoms)
        for g in geoms:
            if g.is_empty or g.area < 1.0:
                continue
            m = trimesh.creation.extrude_polygon(g, h)
            m.unmerge_vertices()
            nz = m.face_normals[:, 2]
            wall_m = m.copy()
            wall_m.update_faces(np.abs(nz) < 0.2)
            roof_m = m.copy()
            roof_m.update_faces(nz > 0.8)
            if len(wall_m.faces):
                walls.append(wall_m)
            if len(roof_m.faces):
                roofs.append(roof_m)
    return walls, roofs


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--bbox", nargs=4, type=float, required=True,
                    metavar=("S", "W", "N", "E"))
    ap.add_argument("--osm", default=None, help="saved Overpass JSON (offline)")
    ap.add_argument("--source", default="", help="free-text data source for the report")
    ap.add_argument("--out", required=True)
    args = ap.parse_args()

    s, w, n, e = args.bbox
    if args.osm:
        data = json.loads(Path(args.osm).read_text(encoding="utf-8"))
    else:
        data = fetch_overpass(s, w, n, e)

    lat0, lon0 = (s + n) / 2, (w + e) / 2
    corners = [to_metres(la, lo, lat0, lon0) for la, lo in ((s, w), (s, e), (n, e), (n, w))]
    box = Polygon(corners)

    roads, buildings, stats = build(data, (s, w, n, e))
    road_by_class = {c: unary_union(p).intersection(box) for c, p in roads.items()}
    road_union = unary_union([g for g in road_by_class.values() if not g.is_empty]) \
        if road_by_class else Polygon()
    sidewalk = road_union.buffer(SIDEWALK_W, join_style=2).difference(road_union).intersection(box)
    buildings = [(p.intersection(box), h) for p, h in buildings]
    buildings = [(p, h) for p, h in buildings if not p.is_empty]

    to_y_up = trimesh.transformations.rotation_matrix(-np.pi / 2, [1, 0, 0])
    scene = trimesh.Scene()

    asphalt_img = surface_texture("asphalt")
    concrete_img = surface_texture("concrete")
    roof_img = surface_texture("roof")

    for cls, geom in road_by_class.items():
        if geom.is_empty:
            continue
        m = trimesh.util.concatenate(extrude_all([(geom, ROAD_SURFACE_M)]))
        uv = planar_uv(m, 8.0)
        m.apply_transform(to_y_up)
        m.visual = TextureVisuals(
            uv=uv,
            material=PBRMaterial(baseColorTexture=asphalt_img,
                                 baseColorFactor=[255, 255, 255, 255],
                                 metallicFactor=0.0, roughnessFactor=0.95),
        )
        scene.add_geometry(m, geom_name=f"road_{cls}")

    if not sidewalk.is_empty:
        m = trimesh.util.concatenate(extrude_all([(sidewalk, SIDEWALK_M)]))
        uv = planar_uv(m, 4.0)
        m.apply_transform(to_y_up)
        m.visual = TextureVisuals(
            uv=uv,
            material=PBRMaterial(baseColorTexture=concrete_img,
                                 baseColorFactor=[255, 255, 255, 255],
                                 metallicFactor=0.0, roughnessFactor=0.9),
        )
        scene.add_geometry(m, geom_name="sidewalk")

    groups = {}
    for poly, h in buildings:
        key = (tint_index(poly, len(BUILDING_PALETTE)),
               variant_index(poly, N_FACADE_VARIANTS))
        groups.setdefault(key, []).append((poly, h))
    facade_imgs = {}
    for (idx, var), items in sorted(groups.items()):
        walls, roofs = building_parts(items)
        if walls:
            if var not in facade_imgs:
                facade_imgs[var] = facade_texture(var)
            wm = trimesh.util.concatenate(walls)
            uv = np.vstack([wall_uv(w) for w in walls])
            wm.apply_transform(to_y_up)
            # PBRMaterial.baseColorFactor is 0-255 in this trimesh build; it is
            # divided by 255 on export. Passing 0-1 makes the material black.
            tint = list(BUILDING_PALETTE[idx])
            wm.visual = TextureVisuals(
                uv=uv,
                material=PBRMaterial(baseColorTexture=facade_imgs[var],
                                     baseColorFactor=tint,
                                     metallicFactor=0.0, roughnessFactor=0.9),
            )
            scene.add_geometry(wm, geom_name=f"facade_{idx}_{var}")
        if roofs:
            rm = trimesh.util.concatenate(roofs)
            uv = planar_uv(rm, 6.0)
            rm.apply_transform(to_y_up)
            rm.visual = TextureVisuals(
                uv=uv,
                material=PBRMaterial(baseColorTexture=roof_img,
                                     baseColorFactor=[255, 255, 255, 255],
                                     metallicFactor=0.0, roughnessFactor=0.95),
            )
            scene.add_geometry(rm, geom_name=f"roof_{idx}_{var}")

    out = Path(args.out)
    out.mkdir(parents=True, exist_ok=True)
    scene.export(str(out / "block.glb"))

    tri = int(sum(len(g.faces) for g in scene.geometry.values()))
    vert = int(sum(len(g.vertices) for g in scene.geometry.values()))
    span_x = (e - w) * 111320 * math.cos(math.radians((s + n) / 2))
    span_y = (n - s) * 110574
    report = {
        "bbox": {"S": s, "W": w, "N": n, "E": e},
        "size_m": [round(span_x, 1), round(span_y, 1)],
        "source": args.source,
        **stats,
        "road_surface_area_m2": round(road_union.area, 1),
        "sidewalk_area_m2": round(sidewalk.area, 1),
        "building_footprint_area_m2": round(sum(p.area for p, _ in buildings), 1),
        "geometry_groups": sorted(scene.geometry.keys()),
        "triangles": tri,
        "vertices": vert,
        "scaleCalibrated": False,
        "note": "blockout from OSM footprints; heights partly guessed; no DEM, no textures",
    }
    (out / "report.json").write_text(json.dumps(report, indent=2, ensure_ascii=False), encoding="utf-8")
    print(json.dumps(report, indent=2, ensure_ascii=False))
    print("BLOCKOUT_DONE", out / "block.glb")


if __name__ == "__main__":
    main()
