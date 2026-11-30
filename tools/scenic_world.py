"""Build a metric 3D scene from OSM features + a DEM, as a GLB plus metadata.

Data in, geometry out.  No image generation, no learned model: every object comes
from a tagged feature, and every number that is invented is counted in the report.

  terrain    a grid mesh sampled from the DEM, vertex-coloured by height/slope
  water      OSM water polygons, draped at the lowest point of their own shoreline
  roads      OSM highways as ribbons, width by class, following the terrain
  buildings  OSM footprints extruded, height from tags or levels, guessed heights counted
  trees      procedural low-poly trees inside wooded polygons
  barriers   wall/fence/hedge ways as thin walls

  python tools/scenic_world.py --osm tools/samples/westlake.json \
      --dem out/dem/westlake.npz --out out/westlake --name "西湖景区"
"""
import argparse
import datetime
import json
import math
from pathlib import Path

import numpy as np
import trimesh
from shapely.geometry import Point, Polygon
from shapely.ops import unary_union
from trimesh.visual import TextureVisuals
from trimesh.visual.material import PBRMaterial

from osm_blockout_demo import BUILDING_PALETTE, facade_texture, tint_index

ROAD_WIDTH = {
    "motorway": 14.0, "trunk": 12.0, "primary": 11.0, "secondary": 9.0,
    "tertiary": 8.0, "unclassified": 6.0, "residential": 6.0, "service": 4.0,
    "living_street": 4.5, "pedestrian": 4.0, "footway": 2.2, "path": 1.6,
    "steps": 2.0, "track": 3.0, "cycleway": 2.2, "bridleway": 2.0,
}
ROAD_COLOUR = {
    "motorway": (74, 76, 80), "trunk": (74, 76, 80), "primary": (78, 80, 84),
    "secondary": (82, 84, 88), "tertiary": (86, 88, 92),
    "residential": (96, 96, 98), "service": (104, 102, 98),
    "living_street": (120, 116, 108), "pedestrian": (150, 142, 128),
    "footway": (152, 144, 128), "path": (128, 112, 88), "steps": (140, 136, 128),
    "track": (132, 118, 94), "cycleway": (150, 142, 128), "bridleway": (128, 112, 88),
}
DEFAULT_ROAD = (110, 108, 104)
WOODED = ("natural=wood", "landuse=forest", "natural=scrub", "leisure=park",
          "leisure=garden", "landuse=grass", "natural=grassland", "landuse=meadow")


class Geo:
    """Local metric frame: +x east, +z south, y up. Valid over a few kilometres."""

    def __init__(self, lat_c, lon_c):
        self.lat_c, self.lon_c = lat_c, lon_c
        self.mx = 111320.0 * math.cos(math.radians(lat_c))
        self.mz = 110540.0

    def xz(self, lat, lon):
        return ((lon - self.lon_c) * self.mx, -(lat - self.lat_c) * self.mz)

    def latlon(self, x, z):
        return (self.lat_c - z / self.mz, self.lon_c + x / self.mx)


class Dem:
    def __init__(self, path):
        data = np.load(path)
        self.h = data["heights"].astype(np.float64)
        self.lat0 = float(data["lat0"])
        self.lon0 = float(data["lon0"])
        self.dlat = float(data["dlat"])
        self.dlon = float(data["dlon"])

    def at(self, lat, lon):
        fy = float(np.clip((lat - self.lat0) / self.dlat, 0, self.h.shape[0] - 1.001))
        fx = float(np.clip((lon - self.lon0) / self.dlon, 0, self.h.shape[1] - 1.001))
        y0, x0 = int(fy), int(fx)
        ty, tx = fy - y0, fx - x0
        h = self.h
        return (h[y0, x0] * (1 - ty) * (1 - tx) + h[y0 + 1, x0] * ty * (1 - tx)
                + h[y0, x0 + 1] * (1 - ty) * tx + h[y0 + 1, x0 + 1] * ty * tx)


def paint(mesh, colour):
    rgba = np.array([colour[0], colour[1], colour[2], 255], dtype=np.uint8)
    mesh.visual.vertex_colors = np.tile(rgba, (len(mesh.vertices), 1))
    return mesh


LANDUSE_TINT = {
    "landuse=forest": ((58, 82, 52), 0.65),
    "natural=wood": ((56, 80, 50), 0.65),
    "natural=scrub": ((74, 92, 58), 0.5),
    "landuse=grass": ((104, 130, 78), 0.55),
    "natural=grassland": ((106, 132, 80), 0.55),
    "landuse=meadow": ((108, 134, 80), 0.55),
    "leisure=park": ((96, 126, 74), 0.5),
    "leisure=garden": ((92, 128, 76), 0.5),
    "landuse=farmland": ((128, 128, 84), 0.45),
    "landuse=residential": ((126, 122, 116), 0.45),
    "landuse=commercial": ((124, 120, 118), 0.45),
    "landuse=retail": ((126, 118, 116), 0.45),
    "landuse=industrial": ((118, 116, 114), 0.45),
    "natural=bare_rock": ((132, 128, 122), 0.6),
    "natural=beach": ((186, 172, 138), 0.6),
    "natural=sand": ((186, 172, 138), 0.6),
}


def apply_landuse_tints(cols, lats, lons, polygons):
    """Blend land-use colours into the terrain vertex colours (vectorised)."""
    import shapely
    nz, nx = len(lats), len(lons)
    xx, yy = np.meshgrid(lons, lats)
    for item in polygons:
        area = item.get("area") or ""
        spec = LANDUSE_TINT.get(area)
        if not spec:
            continue
        colour, weight = spec
        for ring in item["rings"]:
            poly = Polygon([(lon, lat) for lat, lon in ring])
            if poly.is_empty or poly.area <= 0:
                continue
            try:
                mask = shapely.contains_xy(poly, xx, yy)
            except Exception:
                continue
            if not mask.any():
                continue
            region = cols[mask][:, :3] * (1 - weight) + np.array(colour) * weight
            cols[mask] = np.column_stack(
                [region, np.full(len(region), 255)]).astype(np.uint8)
    return cols


def terrain_mesh(dem, geo, bbox, step_m, polygons=None):
    s, w, n, e = bbox
    x0, z0 = geo.xz(n, w)
    x1, z1 = geo.xz(s, e)
    nx = max(2, int(round(abs(x1 - x0) / step_m)))
    nz = max(2, int(round(abs(z1 - z0) / step_m)))
    xs = np.linspace(x0, x1, nx + 1)
    zs = np.linspace(z0, z1, nz + 1)
    lats = np.linspace(n, s, nz + 1)
    lons = np.linspace(w, e, nx + 1)
    verts = np.zeros(((nz + 1) * (nx + 1), 3))
    heights = np.zeros((nz + 1, nx + 1))
    for j in range(nz + 1):
        for i in range(nx + 1):
            h = dem.at(lats[j], lons[i])
            heights[j, i] = h
            verts[j * (nx + 1) + i] = [xs[i], h, zs[j]]
    dem_min, dem_max = float(heights.min()), float(heights.max())

    # The DEM is a continuous sheet and otherwise sits on top of the lake mesh.
    # Lower terrain samples inside each mapped water polygon so the water surface
    # is actually visible in 3D. This is a render cut-out approximation, not a
    # bathymetric lake bed.
    if polygons:
        import shapely
        xx, zz = np.meshgrid(xs, zs)
        for item in polygons:
            if not (item.get("area") or "").startswith(("natural=water", "waterway=")):
                continue
            poly_wgs = polygon_from(item)
            if poly_wgs is None or poly_wgs.is_empty:
                continue
            poly_local = to_local_polygon(poly_wgs, geo)
            if poly_local is None or poly_local.is_empty:
                continue
            boundary = list(poly_wgs.exterior.coords)
            water_level = min(dem.at(lat, lon) for lon, lat in boundary) - 0.25
            try:
                inside = shapely.contains_xy(poly_local, xx, zz)
            except Exception:
                continue
            if inside.any():
                heights[inside] = water_level - 1.0
        # replace Y after the water cut-out; triangle connectivity remains the same
        verts[:, 1] = heights.ravel()
    faces = []
    for j in range(nz):
        for i in range(nx):
            a = j * (nx + 1) + i
            b = a + 1
            c = a + nx + 1
            d = c + 1
            faces.append([a, c, b])
            faces.append([b, c, d])
    mesh = trimesh.Trimesh(vertices=verts, faces=np.asarray(faces), process=False)

    gy, gx = np.gradient(heights, step_m)
    slope = np.hypot(gx, gy)
    hmin, hmax = dem_min, dem_max
    span = max(hmax - hmin, 1e-6)
    cols = np.zeros((nz + 1, nx + 1, 4), dtype=np.uint8)
    low = np.array([96, 118, 78], dtype=float)
    high = np.array([128, 120, 108], dtype=float)
    rock = np.array([120, 116, 110], dtype=float)
    for j in range(nz + 1):
        for i in range(nx + 1):
            t = (heights[j, i] - hmin) / span
            steep = min(1.0, slope[j, i] * 1.6)
            c = (low * (1 - t) + high * t) * (1 - steep) + rock * steep
            cols[j, i] = [c[0], c[1], c[2], 255]
    if polygons:
        cols = apply_landuse_tints(cols, lats, lons, polygons)
    mesh.visual.vertex_colors = cols.reshape(-1, 4)
    return mesh, hmin, hmax


def to_local_polygon(poly, geo):
    """WGS84 polygon -> shapely polygon in local metric (x, z)."""
    def ring(coords):
        return [geo.xz(lat, lon) for lon, lat in coords]

    if poly.geom_type != "Polygon":
        return None
    shells = [ring(poly.exterior.coords)]
    holes = [ring(r.coords) for r in poly.interiors]
    return Polygon(shells[0], holes)


def polygon_from(item):
    """OSM rings (lat, lon) -> shapely polygon in WGS84 with holes."""
    outer = Polygon([(lon, lat) for lat, lon in item["rings"][0]])
    holes = [[(lon, lat) for lat, lon in r] for r in item.get("holes", [])]
    if not outer.is_valid:
        outer = outer.buffer(0)
    if outer.is_empty:
        return None
    if not holes:
        return outer
    try:
        with_holes = Polygon(outer.exterior.coords, holes)
        return with_holes if with_holes.is_valid else outer
    except Exception:
        return outer


def drape(points, geo, dem, lift=0.0):
    out = []
    for lat, lon in points:
        x, z = geo.xz(lat, lon)
        out.append([x, dem.at(lat, lon) + lift, z])
    return out


def water_meshes(polygons, geo, dem):
    meshes = []
    for p in polygons:
        area = p.get("area") or ""
        if not area.startswith(("natural=water", "waterway=")):
            continue
        poly = polygon_from(p)
        if poly is None or poly.is_empty:
            continue
        boundary = list(poly.exterior.coords)
        level = min(dem.at(lat, lon) for lon, lat in boundary) - 0.25
        try:
            v2, faces = trimesh.creation.triangulate_polygon(poly)
        except Exception:
            continue
        if faces is None or not len(faces):
            continue
        verts = np.array([[geo.xz(lat, lon)[0], level, geo.xz(lat, lon)[1]] for lon, lat in v2])
        meshes.append((True, paint(trimesh.Trimesh(vertices=verts, faces=faces, process=False),
                                   (58, 104, 126))))

        # shoreline band: 3 m of bank, so the water edge reads from a distance
        local = to_local_polygon(poly, geo)
        if local is None or local.is_empty or local.area < 50:
            continue
        try:
            band = local.buffer(3.0).difference(local)
            bv, bf = trimesh.creation.triangulate_polygon(band)
        except Exception:
            continue
        if bf is None or not len(bf):
            continue
        bverts = np.array([[x, max(level + 0.12, dem.at(*geo.latlon(x, z)) + 0.02), z]
                           for x, z in bv])
        meshes.append((False, paint(trimesh.Trimesh(vertices=bverts, faces=bf, process=False),
                                    (150, 140, 118))))
    return meshes


class WaterIndex:
    """Water polygons in WGS84 with their surface level, for bridge decks."""

    def __init__(self, polygons, dem):
        self.items = []
        for p in polygons:
            area = p.get("area") or ""
            if not area.startswith(("natural=water", "waterway=")):
                continue
            poly = polygon_from(p)
            if poly is None or poly.is_empty:
                continue
            boundary = list(poly.exterior.coords)
            level = min(dem.at(lat, lon) for lon, lat in boundary) - 0.25
            self.items.append((poly, level))

    def level_at(self, lat, lon):
        for poly, level in self.items:
            if poly.contains(Point(lon, lat)):
                return level
        return None


def road_meshes(lines, geo, dem, water=None, sidewalk_width=1.4):
    by_class = {}
    for line in lines:
        cls = line["tags"].get("highway")
        if cls in ROAD_WIDTH and len(line["geometry"]) >= 2:
            by_class.setdefault(cls, []).append(line)
    meshes, sidewalk_verts, sidewalk_faces = [], [], []
    marking_verts, marking_faces = [], []
    for cls, group in by_class.items():
        width = ROAD_WIDTH[cls]
        verts, faces = [], []
        do_sidewalk = cls in {"primary", "secondary", "tertiary", "residential",
                              "unclassified", "living_street"}
        do_marking = cls in {"primary", "secondary", "tertiary", "trunk"}
        for line in group:
            bridge = line["tags"].get("bridge") in {"yes", "viaduct", "boardwalk"}
            pts = []
            for lat, lon in line["geometry"]:
                x, z = geo.xz(lat, lon)
                y = dem.at(lat, lon)
                if bridge and water is not None:
                    level = water.level_at(lat, lon)
                    if level is not None:
                        y = max(y, level + 3.0)   # deck above the water surface
                pts.append([x, y + 0.08, z])
            for i in range(len(pts) - 1):
                ax, ay, az = pts[i]
                bx, by, bz = pts[i + 1]
                dx, dz = bx - ax, bz - az
                length = math.hypot(dx, dz)
                if length < 1e-6:
                    continue
                nx, nz = -dz / length * width / 2, dx / length * width / 2
                base = len(verts)
                verts += [[ax - nx, ay, az - nz], [ax + nx, ay, az + nz],
                          [bx + nx, by, bz + nz], [bx - nx, by, bz - nz]]
                faces += [[base, base + 1, base + 2], [base, base + 2, base + 3]]
                if do_sidewalk and not bridge:
                    # Separate paved strips outside both road edges.
                    for sign in (-1, 1):
                        inner_a = np.array([ax + sign * nx, ay + 0.025, az + sign * nz])
                        inner_b = np.array([bx + sign * nx, by + 0.025, bz + sign * nz])
                        outer_a = inner_a + np.array([sign * (-nz / length) * sidewalk_width,
                                                      0.0,
                                                      sign * (nx / length) * sidewalk_width])
                        outer_b = inner_b + np.array([sign * (-nz / length) * sidewalk_width,
                                                      0.0,
                                                      sign * (nx / length) * sidewalk_width])
                        sb = len(sidewalk_verts)
                        sidewalk_verts += [inner_a.tolist(), outer_a.tolist(),
                                           outer_b.tolist(), inner_b.tolist()]
                        sidewalk_faces += [[sb, sb + 1, sb + 2], [sb, sb + 2, sb + 3]]
                if do_marking:
                    # Dashed centreline: 4 m paint / 8 m gap. Handle long OSM
                    # segments directly; short segments don't get a partial dash.
                    dash, gap, offset = 4.0, 8.0, 0.0
                    while offset + dash <= length:
                        u0, u1 = offset / length, (offset + dash) / length
                        p0 = np.array([ax + dx * u0, ay + (by - ay) * u0 + 0.12,
                                       az + dz * u0])
                        p1 = np.array([ax + dx * u1, ay + (by - ay) * u1 + 0.12,
                                       az + dz * u1])
                        half_mark = 0.07
                        ox, oz = -dz / length * half_mark, dx / length * half_mark
                        mb = len(marking_verts)
                        marking_verts += [[p0[0] - ox, p0[1], p0[2] - oz],
                                          [p0[0] + ox, p0[1], p0[2] + oz],
                                          [p1[0] + ox, p1[1], p1[2] + oz],
                                          [p1[0] - ox, p1[1], p1[2] - oz]]
                        marking_faces += [[mb, mb + 1, mb + 2], [mb, mb + 2, mb + 3]]
                        offset += dash + gap
        if verts:
            meshes.append(paint(trimesh.Trimesh(vertices=np.asarray(verts, float),
                                                faces=np.asarray(faces), process=False),
                                ROAD_COLOUR.get(cls, DEFAULT_ROAD)))
    if sidewalk_verts:
        sidewalk = paint(trimesh.Trimesh(
            vertices=np.asarray(sidewalk_verts, float),
            faces=np.asarray(sidewalk_faces), process=False), (158, 151, 136))
    else:
        sidewalk = None
    markings = None
    if marking_verts:
        markings = paint(trimesh.Trimesh(vertices=np.asarray(marking_verts, float),
                                         faces=np.asarray(marking_faces), process=False),
                         (228, 218, 184))
    return meshes, sidewalk, markings


def building_height(tags):
    raw = tags.get("height")
    if raw:
        try:
            return max(2.0, float(str(raw).replace("m", "").strip())), False
        except ValueError:
            pass
    levels = tags.get("building:levels")
    if levels:
        try:
            return max(2.0, float(levels) * 3.2), False
        except ValueError:
            pass
    # Type-based priors are deliberately explicit and are counted as estimates
    # in report.json; they are better than giving every mapped structure a
    # generic 7 m box, but are not a substitute for measured height tags.
    by_type = {
        "apartments": 15.0, "commercial": 12.0, "office": 18.0,
        "hotel": 18.0, "hospital": 15.0, "school": 9.0,
        "university": 12.0, "college": 12.0, "dormitory": 12.0,
        "retail": 7.0, "industrial": 8.0, "warehouse": 8.0,
        "transportation": 10.0, "train_station": 10.0,
        "temple": 12.0, "shrine": 9.0, "house": 6.5,
        "residential": 7.0, "yes": 7.0,
    }
    return by_type.get(tags.get("building", "yes"), 7.0), True


TO_Y_UP = np.array([[1, 0, 0, 0],
                    [0, 0, 1, 0],
                    [0, -1, 0, 0],
                    [0, 0, 0, 1]], dtype=float)


def wall_uv_yup(mesh, bay=3.0, floor=3.2):
    """Per-vertex UV for a Y-up wall mesh: u along the wall, v = height."""
    uv = np.zeros((len(mesh.vertices), 2))
    for tri in mesh.faces:
        pts = mesh.vertices[tri]
        edges = [(0, 1), (1, 2), (2, 0)]
        best, order = -1.0, None
        for i, j in edges:
            length = float(np.hypot(pts[j][0] - pts[i][0], pts[j][2] - pts[i][2]))
            if length > best:
                best, order = length, (i, j)
        if best < 1e-6:
            continue
        i, j = order
        a, b = pts[i], pts[j]
        if (a[0], a[2]) > (b[0], b[2]):
            a, b = b, a
        tx, tz = (b[0] - a[0]) / best, (b[2] - a[2]) / best
        for k, p in enumerate(pts):
            u = ((p[0] - a[0]) * tx + (p[2] - a[2]) * tz) / bay
            uv[tri[k]] = (u, float(p[1]) / floor)
    return uv


def flip_z(poly):
    """Mirror a local (x, z) polygon about z so a +Z extrusion maps back to +z."""
    shells = [[(x, -z) for x, z in poly.exterior.coords]]
    holes = [[(x, -z) for x, z in r.coords] for r in poly.interiors]
    return Polygon(shells[0], holes)


def hip_roof(part, top_y, colour=(104, 100, 96), pitch=0.34):
    """Hip roof over a footprint: ridge along the long side, four slopes."""
    rect = part.minimum_rotated_rectangle
    if rect.geom_type != "Polygon":
        return None
    pts = list(rect.exterior.coords)[:4]
    if len(pts) < 4:
        return None
    # order the rectangle corners by angle so edges are consecutive
    cx = sum(p[0] for p in pts) / 4
    cz = sum(p[1] for p in pts) / 4
    pts = sorted(pts, key=lambda p: math.atan2(p[1] - cz, p[0] - cx))
    a, b, c, d = pts
    width = math.hypot(b[0] - a[0], b[1] - a[1])
    depth = math.hypot(c[0] - b[0], c[1] - b[1])
    rise = max(1.2, min(7.0, pitch * min(width, depth)))
    long_side = (a, b) if width >= depth else (b, c)
    mid = [((long_side[0][0] + long_side[1][0]) / 2), ((long_side[0][1] + long_side[1][1]) / 2)]
    other = (c, d) if width >= depth else (d, a)
    mid2 = [((other[0][0] + other[1][0]) / 2), ((other[0][1] + other[1][1]) / 2)]

    verts = [[a[0], top_y, a[1]], [b[0], top_y, b[1]],
             [c[0], top_y, c[1]], [d[0], top_y, d[1]],
             [mid[0], top_y + rise, mid[1]], [mid2[0], top_y + rise, mid2[1]]]
    faces = [[0, 1, 4], [1, 2, 5], [1, 5, 4],
             [2, 3, 5], [3, 0, 4], [3, 4, 5],
             [0, 3, 2], [0, 2, 1]]        # underside cap
    mesh = trimesh.Trimesh(vertices=np.asarray(verts, float),
                           faces=np.asarray(faces), process=False)
    return paint(mesh, colour)


def flat_roof(part, top_y, colour=(104, 101, 96)):
    """Flat roof plane following the actual footprint, including holes."""
    try:
        v2, faces = trimesh.creation.triangulate_polygon(flip_z(part))
    except Exception:
        return None
    if faces is None or not len(faces):
        return None
    verts = np.column_stack([v2[:, 0], np.full(len(v2), top_y + 0.04), -v2[:, 1]])
    return paint(trimesh.Trimesh(vertices=verts, faces=faces, process=False), colour)


def building_meshes(polygons, geo, dem, stats):
    """Return wall groups, roofs, and capped small facade-detail meshes."""
    groups, roofs = {}, []
    glass_v, glass_f = [], []
    frame_v, frame_f = [], []
    door_v, door_f = [], []
    detail_windows = 0
    max_detail_windows = 30000

    def add_quad(vertices, faces, points, reverse):
        base = len(vertices)
        vertices.extend(points)
        if reverse:
            faces.extend([[base, base + 3, base + 2], [base, base + 2, base + 1]])
        else:
            faces.extend([[base, base + 1, base + 2], [base, base + 2, base + 3]])

    for p in polygons:
        if not p["tags"].get("building"):
            continue
        poly = polygon_from(p)
        if poly is None or poly.is_empty:
            continue
        local = to_local_polygon(poly, geo)
        if local is None or local.is_empty or local.area < 6.0:
            continue
        btype = p["tags"].get("building", "yes")
        height, guessed = building_height(p["tags"])
        stats["buildings"] += 1
        stats["heights_guessed"] += int(guessed)
        if guessed:
            btype = p["tags"].get("building", "yes")
            stats.setdefault("height_estimates_by_type", {})
            stats["height_estimates_by_type"][btype] = (
                stats["height_estimates_by_type"].get(btype, 0) + 1)
        stats["footprint_m2"] += local.area
        ring = list(poly.exterior.coords)
        heights = [dem.at(lat, lon) for lon, lat in ring]
        # sink the base to the lowest ground under the footprint so a building on
        # a slope has no floating corner, while the top stays at median + height
        ground = min(heights) - 0.5
        total = height + (float(np.median(heights)) - ground)
        parts = [local] if local.geom_type == "Polygon" else list(local.geoms)
        for part in parts:
            if part.area < 6.0:
                continue
            mesh = trimesh.creation.extrude_polygon(flip_z(part), total)
            mesh.apply_transform(TO_Y_UP)
            mesh.apply_translation([0, ground, 0])
            mesh.unmerge_vertices()
            normals = mesh.face_normals
            wall_m = mesh.copy()
            wall_m.update_faces(np.abs(normals[:, 1]) < 0.4)
            if len(wall_m.faces):
                groups.setdefault(tint_index(part, len(BUILDING_PALETTE)), []).append(wall_m)

            # Explicit shallow glass + frame geometry on long exterior walls.
            # The repeated facade atlas remains underneath, while these details
            # catch lighting/parallax in close-up. Cap complexity for city-scale
            # jobs so this stays suitable for real-time browsing.
            if detail_windows < max_detail_windows:
                coords = list(part.exterior.coords)
                signed_area = sum(
                    coords[i][0] * coords[i + 1][1] -
                    coords[i + 1][0] * coords[i][1]
                    for i in range(len(coords) - 1)
                ) * 0.5
                winding = 1.0 if signed_area >= 0 else -1.0
                floors = max(1, min(12, int(round(height / 3.2))))
                for i in range(len(coords) - 1):
                    ax, az = coords[i]
                    bx, bz = coords[i + 1]
                    dx, dz = bx - ax, bz - az
                    length = math.hypot(dx, dz)
                    if length < 4.2:
                        continue
                    tx, tz = dx / length, dz / length
                    nx, nz = winding * dz / length, winding * -dx / length
                    cols = max(1, int(length // 3.6))
                    spacing = length / (cols + 1)
                    ww = min(1.25, spacing * 0.52)
                    wh = min(1.45, max(0.9, (height / floors) * 0.48))
                    for row in range(floors):
                        yb = ground + 0.72 + row * 3.2
                        yt = yb + wh
                        if yt > ground + total - 0.35:
                            continue
                        for col in range(cols):
                            if detail_windows >= max_detail_windows:
                                break
                            center_s = spacing * (col + 1)
                            cx = ax + tx * center_s
                            cz = az + tz * center_s

                            def point(s, y, offset):
                                return [cx + tx * s + nx * offset,
                                        y, cz + tz * s + nz * offset]

                            # Dark pane, slightly proud of the facade.
                            pane = [point(-ww / 2, yb, 0.035),
                                    point(ww / 2, yb, 0.035),
                                    point(ww / 2, yt, 0.035),
                                    point(-ww / 2, yt, 0.035)]
                            reverse = winding > 0
                            add_quad(glass_v, glass_f, pane, reverse)

                            # Four light stone frame strips, lifted a little farther
                            # forward to avoid z-fighting with the wall and glass.
                            frame_offset = 0.052
                            fw, fh = 0.055, 0.055
                            strips = [
                                [point(-ww/2-fw, yb-fh, frame_offset),
                                 point(ww/2+fw, yb-fh, frame_offset),
                                 point(ww/2+fw, yb, frame_offset),
                                 point(-ww/2-fw, yb, frame_offset)],
                                [point(-ww/2-fw, yt, frame_offset),
                                 point(ww/2+fw, yt, frame_offset),
                                 point(ww/2+fw, yt+fh, frame_offset),
                                 point(-ww/2-fw, yt+fh, frame_offset)],
                                [point(-ww/2-fw, yb, frame_offset),
                                 point(-ww/2, yb, frame_offset),
                                 point(-ww/2, yt, frame_offset),
                                 point(-ww/2-fw, yt, frame_offset)],
                                [point(ww/2, yb, frame_offset),
                                 point(ww/2+fw, yb, frame_offset),
                                 point(ww/2+fw, yt, frame_offset),
                                 point(ww/2, yt, frame_offset)],
                            ]
                            for strip in strips:
                                add_quad(frame_v, frame_f, strip, reverse)
                            # Centre mullion makes the window read at a distance.
                            mullion = [point(-0.025, yb, 0.061),
                                       point(0.025, yb, 0.061),
                                       point(0.025, yt, 0.061),
                                       point(-0.025, yt, 0.061)]
                            add_quad(frame_v, frame_f, mullion, reverse)
                            detail_windows += 1
                        if detail_windows >= max_detail_windows:
                            break

                # One recessed door on the longest ground-floor facade.
                if coords and btype not in {"roof", "yes_no"}:
                    edges = [(math.hypot(coords[i+1][0]-coords[i][0],
                                         coords[i+1][1]-coords[i][1]), i)
                             for i in range(len(coords)-1)]
                    if edges:
                        _, ei = max(edges)
                        ax, az = coords[ei]
                        bx, bz = coords[ei+1]
                        dx, dz = bx-ax, bz-az
                        length = math.hypot(dx, dz)
                        if length >= 5.0:
                            tx, tz = dx/length, dz/length
                            nx, nz = winding*dz/length, winding*-dx/length
                            cx, cz = (ax+bx)/2, (az+bz)/2
                            door_w, door_h = min(1.05, length*0.18), min(2.15, height*0.42)
                            pts = [[cx-tx*door_w/2+nx*0.045,ground+0.05,cz-tz*door_w/2+nz*0.045],
                                   [cx+tx*door_w/2+nx*0.045,ground+0.05,cz+tz*door_w/2+nz*0.045],
                                   [cx+tx*door_w/2+nx*0.045,ground+door_h,cz+tz*door_w/2+nz*0.045],
                                   [cx-tx*door_w/2+nx*0.045,ground+door_h,cz-tz*door_w/2+nz*0.045]]
                            add_quad(door_v, door_f, pts, winding > 0)
            tags = p["tags"]
            btype = tags.get("building", "yes")
            roof_shape = tags.get("roof:shape", "").lower()
            flat = (roof_shape in {"flat", "skillion"} or btype in {
                "apartments", "commercial", "office", "hotel", "hospital",
                "school", "university", "college", "dormitory", "industrial",
                "warehouse", "retail", "transportation", "train_station",
            })
            if flat:
                roof = flat_roof(part, ground + total)
            else:
                roof = hip_roof(part, ground + total,
                                colour=(92, 88, 84) if btype not in
                                {"temple", "shrine", "pagoda", "chapel"} else (78, 66, 60))
            if roof is not None:
                roofs.append(roof)
    glass = (paint(trimesh.Trimesh(vertices=np.asarray(glass_v, float),
                                   faces=np.asarray(glass_f), process=False),
                   (36, 66, 82)) if glass_v else None)
    frames = (paint(trimesh.Trimesh(vertices=np.asarray(frame_v, float),
                                    faces=np.asarray(frame_f), process=False),
                    (182, 168, 140)) if frame_v else None)
    doors = (paint(trimesh.Trimesh(vertices=np.asarray(door_v, float),
                                   faces=np.asarray(door_f), process=False),
                   (82, 59, 42)) if door_v else None)
    stats["facade_windows"] = detail_windows
    return groups, roofs, glass, frames, doors


def tree_mesh(polygons, geo, dem, stats, spacing=13.0, max_trees=4000):
    wooded = []
    for p in polygons:
        if (p.get("area") or "") not in WOODED:
            continue
        poly = polygon_from(p)
        if poly is None or poly.is_empty:
            continue
        local = to_local_polygon(poly, geo)
        if local is not None and not local.is_empty:
            wooded.append(local)
    if not wooded:
        return None
    union = unary_union(wooded)
    water_local = []
    for p in polygons:
        if not (p.get("area") or "").startswith(("natural=water", "waterway=")):
            continue
        poly = polygon_from(p)
        if poly is None or poly.is_empty:
            continue
        local = to_local_polygon(poly, geo)
        if local is not None and not local.is_empty:
            water_local.append(local)
    if water_local:
        union = union.difference(unary_union(water_local))
    minx, minz, maxx, maxz = union.bounds
    rng = np.random.default_rng(7)
    parts = []
    xs = np.arange(minx, maxx, spacing)
    zs = np.arange(minz, maxz, spacing)
    for x in xs:
        for z in zs:
            if len(parts) >= max_trees * 2:
                break
            px = x + rng.random() * spacing
            pz = z + rng.random() * spacing
            if not union.contains(Point(px, pz)):
                continue
            lat, lon = geo.latlon(px, pz)
            base = dem.at(lat, lon)
            h = 5.5 + rng.random() * 6.5
            r = 1.0 + rng.random() * 1.1
            trunk = trimesh.creation.cylinder(radius=0.16, height=h * 0.4, sections=5)
            trunk.apply_translation([px, base + h * 0.2, pz])
            shade = 0.75 + rng.random() * 0.35
            paint(trunk, (70, 56, 44))
            if rng.random() < 0.55:
                crown = trimesh.creation.cone(radius=r * 1.6, height=h, sections=7)
                crown.apply_translation([px, base + h * 0.55, pz])
                paint(crown, (int(46 * shade), int(88 * shade), int(54 * shade)))
            else:
                crown = trimesh.creation.icosphere(subdivisions=0, radius=r * 1.5)
                crown.apply_scale([1.0, 0.85, 1.0])
                crown.apply_translation([px, base + h * 0.62, pz])
                paint(crown, (int(66 * shade), int(104 * shade), int(50 * shade)))
            parts.extend([trunk, crown])
    stats["trees"] = len(parts) // 2
    if not parts:
        return None
    return trimesh.util.concatenate(parts)


def barrier_meshes(lines, geo, dem):
    verts, faces = [], []
    for line in lines:
        kind = line["tags"].get("barrier")
        if kind not in {"wall", "fence", "hedge"}:
            continue
        pts = drape(line["geometry"], geo, dem)
        h = 1.8 if kind == "hedge" else 1.4
        for i in range(len(pts) - 1):
            ax, ay, az = pts[i]
            bx, by, bz = pts[i + 1]
            if math.hypot(bx - ax, bz - az) < 0.5:
                continue
            base = len(verts)
            verts += [[ax, ay, az], [bx, by, bz], [bx, by + h, bz], [ax, ay + h, az]]
            faces += [[base, base + 1, base + 2], [base, base + 2, base + 3]]
    if not verts:
        return None
    return paint(trimesh.Trimesh(vertices=np.asarray(verts, float),
                                 faces=np.asarray(faces), process=False),
                 (126, 120, 110))


POI_COLOURS = {
    "tourism": (230, 176, 64),
    "historic": (190, 108, 64),
    "amenity": (72, 156, 208),
    "leisure": (74, 174, 104),
    "man_made": (190, 182, 150),
    "shop": (196, 116, 184),
}


def poi_mesh(pois, geo, dem, max_markers=300):
    """Small, distinguishable map pins for named attractions and facilities."""
    ranked = []
    for poi in pois:
        tags = poi.get("tags", {})
        kind = next((k for k in ("tourism", "historic", "amenity", "leisure",
                                 "man_made", "shop") if k in tags), None)
        if not kind or not tags.get("name"):
            continue
        # Prefer named attractions / landmarks over generic amenities.
        priority = (0 if kind in ("tourism", "historic") else
                    1 if kind in ("man_made", "leisure") else 2)
        ranked.append((priority, poi, kind))
    ranked.sort(key=lambda row: (row[0], row[1]["tags"].get("name", "")))
    ranked = ranked[:max_markers]
    parts, labels = [], []
    for _, poi, kind in ranked:
        x, z = geo.xz(poi["lat"], poi["lon"])
        y = dem.at(poi["lat"], poi["lon"])
        stem = trimesh.creation.cylinder(radius=0.28, height=3.0, sections=6)
        stem.apply_translation([x, y + 1.5, z])
        cap = trimesh.creation.icosphere(subdivisions=1, radius=0.8)
        cap.apply_translation([x, y + 3.4, z])
        colour = POI_COLOURS[kind]
        paint(stem, colour)
        paint(cap, colour)
        parts.extend([stem, cap])
        labels.append({
            "name": poi["tags"]["name"],
            "kind": kind,
            "lat": poi["lat"],
            "lon": poi["lon"],
        })
    if not parts:
        return None, labels
    return trimesh.util.concatenate(parts), labels


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--osm", required=True)
    ap.add_argument("--dem", required=True)
    ap.add_argument("--out", required=True)
    ap.add_argument("--name", default="scenic area")
    ap.add_argument("--terrain-step", type=float, default=14.0)
    ap.add_argument("--tree-spacing", type=float, default=13.0)
    ap.add_argument("--max-trees", type=int, default=4000)
    ap.add_argument("--world-id", default=None,
                    help="also write a world.json entry (for the /worlds viewer)")
    args = ap.parse_args()

    payload = json.loads(Path(args.osm).read_text(encoding="utf-8"))
    # extracts made before buildings were classified as areas kept them as closed
    # lines; salvage those so the builder works with either layout
    salvaged, keep_lines = [], []
    for line in payload["lines"]:
        tags, geom = line["tags"], line["geometry"]
        if tags.get("building") and len(geom) >= 4 and geom[0] == geom[-1]:
            salvaged.append({"id": line["id"], "tags": tags, "rings": [geom],
                             "area": f"building={tags['building']}"})
        else:
            keep_lines.append(line)
    if salvaged:
        payload["polygons"].extend(salvaged)
        payload["lines"] = keep_lines
    s, w, n, e = payload["bbox"]
    geo = Geo((s + n) / 2, (w + e) / 2)
    dem = Dem(args.dem)

    stats = {"buildings": 0, "heights_guessed": 0, "footprint_m2": 0.0,
             "water_polygons": 0, "road_groups": 0, "trees": 0,
             "pois": len(payload["pois"]), "poi_markers": 0,
             "height_estimates_by_type": {}}
    scene = trimesh.Scene()

    terrain, hmin, hmax = terrain_mesh(dem, geo, payload["bbox"], args.terrain_step,
                                       payload["polygons"])
    scene.add_geometry(terrain, geom_name="terrain")

    for i, (is_water, m) in enumerate(water_meshes(payload["polygons"], geo, dem)):
        scene.add_geometry(m, geom_name=("water_" if is_water else "shore_") + str(i))
        stats["water_polygons"] += int(is_water)

    water = WaterIndex(payload["polygons"], dem)
    road_groups, sidewalks, road_markings = road_meshes(payload["lines"], geo, dem, water)
    for i, m in enumerate(road_groups):
        scene.add_geometry(m, geom_name=f"road_{i}")
        stats["road_groups"] += 1
    if sidewalks is not None:
        scene.add_geometry(sidewalks, geom_name="sidewalks")
    if road_markings is not None:
        scene.add_geometry(road_markings, geom_name="road_markings")

    groups, roofs, windows, window_frames, doors = building_meshes(
        payload["polygons"], geo, dem, stats)
    imgs = {}
    for key, parts in groups.items():
        walls = trimesh.util.concatenate(parts)
        uv = np.vstack([wall_uv_yup(p) for p in parts])
        variant = key % 6
        if variant not in imgs:
            imgs[variant] = facade_texture(variant)
        walls.visual = TextureVisuals(
            uv=uv,
            material=PBRMaterial(baseColorTexture=imgs[variant],
                                 baseColorFactor=list(BUILDING_PALETTE[key]),
                                 metallicFactor=0.0, roughnessFactor=0.9),
        )
        scene.add_geometry(walls, geom_name=f"walls_{key}")
    if roofs:
        roof_mesh = paint(trimesh.util.concatenate(roofs), (120, 116, 112))
        scene.add_geometry(roof_mesh, geom_name="roofs")
    if windows is not None:
        scene.add_geometry(windows, geom_name="window_glass")
    if window_frames is not None:
        scene.add_geometry(window_frames, geom_name="window_frames")
    if doors is not None:
        scene.add_geometry(doors, geom_name="building_doors")

    trees = tree_mesh(payload["polygons"], geo, dem, stats,
                      spacing=args.tree_spacing, max_trees=args.max_trees)
    if trees is not None:
        scene.add_geometry(trees, geom_name="trees")

    barriers = barrier_meshes(payload["lines"], geo, dem)
    if barriers is not None:
        scene.add_geometry(barriers, geom_name="barriers")

    markers, poi_labels = poi_mesh(payload["pois"], geo, dem)
    if markers is not None:
        scene.add_geometry(markers, geom_name="poi_markers")
        stats["poi_markers"] = len(poi_labels)

    out = Path(args.out)
    out.mkdir(parents=True, exist_ok=True)
    glb = out / "mesh.glb"
    glb.write_bytes(scene.export(file_type="glb"))

    report = {
        "name": args.name,
        "bbox": payload["bbox"],
        "terrain": {"min_m": round(hmin, 1), "max_m": round(hmax, 1),
                    "step_m": args.terrain_step},
        "counts": stats,
        "triangles": int(sum(len(g.faces) for g in scene.geometry.values())),
        "verts": int(sum(len(g.vertices) for g in scene.geometry.values())),
        "glbMB": round(glb.stat().st_size / 1e6, 2),
        "heightSource": {
            "tagged": stats["buildings"] - stats["heights_guessed"],
            "guessed": stats["heights_guessed"],
            "guessedFraction": round(stats["heights_guessed"] / max(stats["buildings"], 1), 3),
        },
        "attribution": [
            "© OpenStreetMap contributors, ODbL 1.0",
            "Elevation: SRTM 1 arc-second via AWS Open Data (elevation-tiles-prod)",
        ],
    }
    (out / "report.json").write_text(json.dumps(report, indent=2), encoding="utf-8")
    (out / "poi_labels.json").write_text(
        json.dumps(poi_labels, ensure_ascii=False, indent=2), encoding="utf-8")

    if args.world_id:
        s, w, n, e = payload["bbox"]
        x0, z0 = geo.xz(n, w)
        x1, z1 = geo.xz(s, e)
        cx, cz = (x0 + x1) / 2, (z0 + z1) / 2
        span = max(abs(x1 - x0), abs(z1 - z0))
        world = {
            "name": args.name,
            "source": ("OpenStreetMap extract → tools/osm_extract_scenic.py; "
                       "DEM: SRTM 1\" via AWS elevation-tiles-prod → tools/dem_srtm.py"),
            "provider": "local",
            "kind": "mesh",
            "mode": "scenic-osm",
            "quality": "needs_review",
            "qualityReason": (
                f"由真实地图数据生成：地形来自 SRTM（{report['terrain']['min_m']}–"
                f"{report['terrain']['max_m']} m），道路/水体/建筑轮廓来自 OSM。"
                f"{stats['buildings']} 栋建筑中 {stats['heights_guessed']} 栋高度为推定值；"
                f"外立面追加了 {stats.get('facade_windows', 0)} 个程序窗框/玻璃面板；"
                f"树木为程序化摆放（{stats['trees']} 棵），不代表实测树种与位置；"
                "立面为程序生成窗户贴图，非实拍。可商用需保留 OSM 署名（ODbL）。"),
            "note": (f"{len(payload['pois'])} 个 POI；{stats['water_polygons']} 个水面；"
                     f"{stats['road_groups']} 组道路；{stats['buildings']} 栋建筑；"
                     f"{report['triangles']} 三角面"),
            "verts": report["verts"],
            "faces": report["triangles"],
            "glbMB": report["glbMB"],
            "textured": True,
            "scaleCalibrated": True,
            "scaleNote": "米制，局部等距投影；SRTM 30 m 网格，地形精度约 ±10 m",
            "attribution": report["attribution"],
            "camera": [cx + span * 0.55, 120.0, cz + span * 0.75],
            "target": [cx, 0.0, cz],
            "createdAt": datetime.date.today().isoformat(),
        }
        (out / "world.json").write_text(json.dumps(world, ensure_ascii=False, indent=2),
                                        encoding="utf-8")
        print("WORLD_JSON", out / "world.json")

    print("SCENIC_DONE", json.dumps(report))


if __name__ == "__main__":
    main()
