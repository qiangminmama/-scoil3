"""Build a georeferenced map mesh from OSM features and USGS elevation."""

from __future__ import annotations

import argparse
import io
import json
import math
import os
import re
import shutil
import xml.etree.ElementTree as ET
from datetime import datetime, timezone
from pathlib import Path
from threading import BoundedSemaphore
from uuid import uuid4
from zipfile import ZIP_DEFLATED, ZipFile

import httpx
import numpy as np
import shapely
import trimesh
from fastapi import APIRouter, File, Form, HTTPException, UploadFile
from PIL import Image
from pydantic import BaseModel, Field, model_validator
from shapely.geometry import LineString, Polygon, box
from shapely.ops import polygonize, split, unary_union

from app.local_world import ROOT

router = APIRouter(prefix="/api/map-worlds", tags=["map-worlds"])
USGS = "https://elevation.nationalmap.gov/arcgis/rest/services/3DEPElevation/ImageServer"
NAIP = "https://imagery.nationalmap.gov/arcgis/rest/services/USGSNAIPPlus/ImageServer"
MAX_IMAGERY_BYTES = 64 * 1024**2
OSM = "https://www.openstreetmap.org/copyright"
METRES_PER_DEGREE = 111_195
BUILD_SLOTS = BoundedSemaphore(2)
ATTRIBUTION = """Map data © OpenStreetMap contributors — https://www.openstreetmap.org/copyright
OSM source data is available under the Open Database License 1.0:
https://opendatacommons.org/licenses/odbl/1-0/
Elevation data courtesy of USGS 3D Elevation Program (3DEP):
https://www.usgs.gov/3d-elevation-program

Keep visible attribution when presenting the map or model. The original map
extract is included. ODbL obligations also apply to distribution of any
derivative database. See https://osmfoundation.org/wiki/Licence/Attribution_Guidelines
"""


class MapRequest(BaseModel):
    name: str = Field(min_length=1, max_length=100)
    west: float = Field(ge=-180, le=180)
    south: float = Field(ge=-85, le=85)
    east: float = Field(ge=-180, le=180)
    north: float = Field(ge=-85, le=85)
    aerial_imagery: bool = False

    @property
    def origin(self) -> tuple[float, float]:
        return (self.west + self.east) / 2, (self.south + self.north) / 2

    @property
    def longitude_scale(self) -> float:
        return METRES_PER_DEGREE * math.cos(math.radians(self.origin[1]))

    @property
    def size(self) -> tuple[float, float]:
        return (self.east - self.west) * self.longitude_scale, (self.north - self.south) * METRES_PER_DEGREE

    @model_validator(mode="after")
    def check_size(self):
        if not all(100 <= distance <= 4000 for distance in self.size):
            raise ValueError("Map extent must be 100–4000 metres along each axis")
        return self

    def project(self, lon: float, lat: float) -> tuple[float, float]:
        return (lon - self.origin[0]) * self.longitude_scale, (self.origin[1] - lat) * METRES_PER_DEGREE


def fetch_sources(area: MapRequest) -> tuple[bytes, bytes, str]:
    bbox = (area.south, area.west, area.north, area.east)
    query = (
        '[out:json][timeout:30];'
        f'nwr{bbox}[~"^(highway|building|building:part|water|waterway|tourism|natural|historic|leisure|amenity)$"~"."];'
        'out geom;'
    )
    overpass = os.getenv("SF_MAP_OVERPASS_URL", "https://overpass-api.de/api/interpreter")
    with httpx.Client(timeout=httpx.Timeout(45, connect=8), follow_redirects=True,
                      headers={"User-Agent": "Scoil3 map-to-3D/1.0"}) as client:
        response = client.get(overpass, params={"data": query})
        response.raise_for_status()
        data = response.json()
        if not isinstance(data, dict) or data.get("remark") or not data.get("elements"):
            raise ValueError("OSM returned an empty or incomplete map extract")
        elevation = client.get(f"{USGS}/exportImage", params={
            "bbox": ",".join(map(str, (area.west, area.south, area.east, area.north))),
            "bboxSR": 4326, "imageSR": 4326, "size": "257,257", "format": "tiff",
            "pixelType": "F32", "adjustAspectRatio": "false", "f": "image",
        })
        elevation.raise_for_status()
    return response.content, elevation.content, overpass


def fetch_imagery(area: MapRequest) -> bytes:
    width, length = area.size
    metres_per_pixel = max(0.6, max(width, length) / 2048)
    params = {
        "bbox": ",".join(map(str, (area.west, area.south, area.east, area.north))),
        "bboxSR": 4326, "imageSR": 4326,
        "size": f"{round(width / metres_per_pixel)},{round(length / metres_per_pixel)}",
        "format": "tiff", "pixelType": "U8", "bandIds": "0,1,2",
        "mosaicRule": json.dumps({"where": "agency = 'USDA' AND vendor = 'USDA-FSA-APFO'"}),
        "adjustAspectRatio": "false", "f": "image",
    }
    with httpx.stream("GET", f"{NAIP}/exportImage", params=params, timeout=httpx.Timeout(55, connect=8)) as response:
        response.raise_for_status()
        raw = bytearray()
        for chunk in response.iter_bytes():
            raw.extend(chunk)
            if len(raw) > MAX_IMAGERY_BYTES:
                raise ValueError("Aerial GeoTIFF exceeds 64 MiB")
    return bytes(raw)


def check_raster_bounds(image: Image.Image, area: MapRequest):
    scale, tie = (image.tag_v2.get(tag) for tag in (33550, 33922))
    keys = image.tag_v2.get(34735, ())
    key_entries = [keys[i:i + 4] for i in range(4, len(keys), 4)]
    if not scale or not tie or (2048, 0, 1, 4326) not in key_entries or (1025, 0, 1, 1) not in key_entries:
        raise ValueError("Source TIFF must use WGS84 geographic coordinates and pixel areas")
    west, north = tie[3] - tie[0] * scale[0], tie[4] + tie[1] * scale[1]
    east, south = west + image.width * scale[0], north - image.height * scale[1]
    if not np.allclose((west, south, east, north), (area.west, area.south, area.east, area.north),
                       rtol=0, atol=1e-6):
        raise ValueError("Source TIFF does not match the requested map bounds")


def aerial_texture(raw: bytes, area: MapRequest) -> Image.Image:
    with Image.open(io.BytesIO(raw)) as image:
        if image.format != "TIFF" or image.mode not in {"RGB", "RGBA"}:
            raise ValueError("Aerial imagery must be an 8-bit RGB GeoTIFF")
        if not all(2 <= dimension <= 4096 for dimension in image.size):
            raise ValueError("Aerial imagery must be between 2 and 4096 pixels per axis")
        check_raster_bounds(image, area)
        if image.mode == "RGBA" and image.getextrema()[3][0] < 255:
            raise ValueError("Aerial imagery is missing coverage in part of the map")
        texture = image.convert("RGB")
        if float(np.asarray(texture)[::8, ::8].std(axis=(0, 1)).max()) < 2:
            raise ValueError("Aerial imagery has no usable coverage in the requested bounds")
        return texture


def osm_elements(raw: bytes) -> tuple[list[dict], str]:
    if not raw.lstrip().startswith(b"<"):
        data = json.loads(raw)
        if not isinstance(data, dict) or data.get("remark") or not isinstance(data.get("elements"), list) or not data["elements"]:
            raise ValueError("OSM extract is empty or incomplete")
        elements = data["elements"]
        nodes = {n["id"]: n for n in elements if n["type"] == "node"}
        ways = {w["id"]: w for w in elements if w["type"] == "way"}
        for way in ways.values():
            if "geometry" not in way:
                way["geometry"] = [nodes[ref] for ref in way.get("nodes", []) if ref in nodes]
        for relation in (element for element in elements if element["type"] == "relation"):
            for member in relation.get("members", []):
                way = ways.get(member.get("ref")) if member.get("type") == "way" else None
                if way and "geometry" not in member:
                    member["geometry"] = way["geometry"]
        return elements, "json"
    root = ET.fromstring(raw)
    nodes = {n.attrib["id"]: {"lon": float(n.attrib["lon"]), "lat": float(n.attrib["lat"])}
             for n in root.findall("node")}
    ways = {w.attrib["id"]: [nodes[n.attrib["ref"]] for n in w.findall("nd") if n.attrib["ref"] in nodes]
            for w in root.findall("way")}
    elements = []
    for feature in root:
        tags = {tag.attrib["k"]: tag.attrib["v"] for tag in feature.findall("tag")}
        if not tags or feature.tag not in {"node", "way", "relation"}:
            continue
        feature_id = feature.attrib["id"]
        element = {"id": feature_id, "type": feature.tag, "tags": tags}
        if feature.tag == "node":
            element.update(nodes[feature_id])
        elif feature.tag == "way":
            element["geometry"] = ways[feature_id]
        else:
            element["members"] = [
                {"type": "way", "role": member.get("role"), "geometry": ways[member.attrib["ref"]]}
                for member in feature.findall("member") if member.attrib["ref"] in ways and member.get("type") == "way"
            ]
        elements.append(element)
    if not elements:
        raise ValueError("OSM extract has no tagged features")
    return elements, "osm"


class Terrain:
    def __init__(self, area: MapRequest, raw: bytes):
        with Image.open(io.BytesIO(raw)) as image:
            if image.format != "TIFF" or image.mode != "F":
                raise ValueError("USGS elevation response is not a Float32 TIFF")
            if not all(2 <= dimension <= 513 for dimension in image.size):
                raise ValueError("Elevation grid must be between 2 and 513 pixels per axis")
            check_raster_bounds(image, area)
            self.values = np.asarray(image, dtype=np.float64)
        if min(self.values.shape) < 2 or not np.all(np.isfinite(self.values)) or not np.all(
            (self.values >= -500) & (self.values <= 9000)
        ):
            raise ValueError("Elevation is unavailable or incomplete over this extent")
        self.base = float(self.values.min())
        width, height = area.size
        rows, columns = self.values.shape
        self.x = np.linspace(-width / 2, width / 2, columns + 1)
        self.z = np.linspace(-height / 2, height / 2, rows + 1)
        self.dx, self.dz = width / columns, height / rows
        x, z = np.meshgrid(self.x, self.z)
        self.vertex_grid = self._interpolate_dem(np.stack((x, z), axis=-1))

    def _interpolate_dem(self, xz):
        rows, columns = self.values.shape
        col = np.clip((xz[..., 0] - self.x[0]) / self.dx - 0.5, 0, columns - 1)
        row = np.clip((xz[..., 1] - self.z[0]) / self.dz - 0.5, 0, rows - 1)
        c, r = col.astype(int).clip(max=columns - 2), row.astype(int).clip(max=rows - 2)
        dx, dz = col - c, row - r
        return ((1 - dz) * ((1 - dx) * self.values[r, c] + dx * self.values[r, c + 1])
                + dz * ((1 - dx) * self.values[r + 1, c] + dx * self.values[r + 1, c + 1]) - self.base)

    def elevation(self, xz):
        rows, columns = self.values.shape
        col = np.clip((xz[..., 0] - self.x[0]) / self.dx, 0, columns)
        row = np.clip((xz[..., 1] - self.z[0]) / self.dz, 0, rows)
        c, r = col.astype(int).clip(max=columns - 1), row.astype(int).clip(max=rows - 1)
        dx, dz = col - c, row - r
        a, b = self.vertex_grid[r, c], self.vertex_grid[r, c + 1]
        c_height, d = self.vertex_grid[r + 1, c], self.vertex_grid[r + 1, c + 1]
        return np.where(dx + dz <= 1, a + (b - a) * dx + (c_height - a) * dz,
                        d + (c_height - d) * (1 - dx) + (b - d) * (1 - dz))

    def drape(self, polygon):
        west, north, east, south = polygon.bounds
        columns = np.arange(max(0, self.x.searchsorted(west, side="right") - 1),
                            min(len(self.x) - 1, self.x.searchsorted(east)))
        rows = np.arange(max(0, self.z.searchsorted(north, side="right") - 1),
                         min(len(self.z) - 1, self.z.searchsorted(south)))
        c, r = (index.ravel() for index in np.meshgrid(columns, rows))
        a = np.column_stack((self.x[c], self.z[r]))
        b = np.column_stack((self.x[c + 1], self.z[r]))
        c_vertex = np.column_stack((self.x[c], self.z[r + 1]))
        d = np.column_stack((self.x[c + 1], self.z[r + 1]))
        triangles = shapely.polygons(np.concatenate((np.stack((a, c_vertex, b), axis=1),
                                                     np.stack((b, c_vertex, d), axis=1))))
        shapely.prepare(polygon)
        intersections = shapely.intersection(polygon, triangles[shapely.intersects(polygon, triangles)])
        for intersection in intersections:
            yield from polygons(intersection)

    def mesh(self, texture=None):
        x, z = np.meshgrid(self.x, self.z)
        y = self.vertex_grid
        vertices = np.column_stack((x.ravel(), y.ravel(), z.ravel()))
        ids = np.arange(x.size).reshape(x.shape)
        a, b, c, d = ids[:-1, :-1].ravel(), ids[:-1, 1:].ravel(), ids[1:, :-1].ravel(), ids[1:, 1:].ravel()
        faces = np.concatenate((np.column_stack((a, c, b)), np.column_stack((b, c, d))))
        if texture is not None:
            uv = np.column_stack(((x.ravel() - self.x[0]) / (self.x[-1] - self.x[0]),
                                  (self.z[-1] - z.ravel()) / (self.z[-1] - self.z[0])))
            material = trimesh.visual.material.PBRMaterial(name="Aerial imagery", baseColorTexture=texture,
                                                            metallicFactor=0, roughnessFactor=0.98)
            visual = trimesh.visual.TextureVisuals(uv=uv, material=material)
            return trimesh.Trimesh(vertices=vertices, faces=faces, visual=visual, process=False)
        slope = np.hypot(*np.gradient(y, self.dz, self.dx))
        rock = np.clip((slope - 0.30) / 1.25, 0, 1).ravel()[:, None]
        colors = np.array([80, 115, 79, 255]) * (1 - rock) + np.array([153, 146, 123, 255]) * rock
        return trimesh.Trimesh(vertices=vertices, faces=faces, vertex_colors=colors.astype(np.uint8), process=False)


def positions(area, geometry):
    return [area.project(node["lon"], node["lat"]) for node in geometry if node is not None]


def area_geometry(area, feature):
    if feature["type"] == "relation":
        rings = {"outer": [], "inner": []}
        for member in feature.get("members", []):
            role = member.get("role") or "outer"
            line = positions(area, member.get("geometry", []))
            if role in rings and len(line) >= 2:
                rings[role].append(LineString(line))
        outer = unary_union(list(polygonize(unary_union(rings["outer"]))))
        inner = unary_union(list(polygonize(unary_union(rings["inner"]))))
        return outer.difference(inner)
    points = positions(area, feature.get("geometry", []))
    if len(points) >= 4 and points[0] == points[-1]:
        return shapely.make_valid(Polygon(points))
    return Polygon()


def polygons(geometry):
    if geometry.is_empty:
        return
    if geometry.geom_type == "Polygon":
        yield shapely.orient_polygons(geometry)
    elif hasattr(geometry, "geoms"):
        for part in geometry.geoms:
            yield from polygons(part)


def tagged_metres(value):
    match = re.fullmatch(r"\s*(\d+(?:\.\d+)?)\s*(m|ft|')?\s*", value or "")
    if match:
        return float(match[1]) * (0.3048 if match[2] in {"ft", "'"} else 1)
    imperial = re.fullmatch(r"""\s*(\d+)'\s*(\d+(?:\.\d+)?)"\s*""", value or "")
    return 0.3048 * float(imperial[1]) + 0.0254 * float(imperial[2]) if imperial else 0


def metre_height(tags):
    height = tagged_metres(tags.get("height"))
    if 1 <= height <= 600:
        return height, "height"
    try:
        levels = float(tags.get("building:levels", "0"))
    except ValueError:
        levels = 0
    if 0.5 <= levels <= 150:
        return levels * 3, "levels"
    defaults = {"cabin": 4, "garage": 3, "garages": 3, "hut": 3, "house": 6, "shed": 2.8,
                "industrial": 7, "warehouse": 7}
    return defaults.get(tags.get("building"), 5), "estimated"


def path_width(layer, tags):
    width = tagged_metres(tags.get("width") or tags.get("est_width"))
    if 0.4 <= width <= 80:
        return width
    highway = tags.get("highway")
    if layer == "Trails":
        return {"footway": 1.6, "path": 1.2, "steps": 1.5, "cycleway": 2.5, "track": 3.4}.get(highway, 2)
    if layer == "Water":
        return 9 if tags["waterway"] == "river" else 2
    if (lanes := tags.get("lanes", "")).isdigit() and 1 <= int(lanes) <= 12:
        return 3.1 * int(lanes)
    return {"service": 3.5, "living_street": 4, "residential": 5.5, "primary": 7.2,
            "motorway": 10.8}.get(highway, 6)


def roof_geometry(polygon, tags, base, height, height_source):
    shape = tags.get("roof:shape")
    dwelling = tags.get("building") in {"house", "detached", "cabin", "hut", "shed"}
    if shape != "gabled" and (shape or not dwelling):
        return polygon, [polygon], lambda xz: np.full(len(xz), base + height), "flat"
    rectangle = polygon.minimum_rotated_rectangle
    if rectangle.area <= 0 or (not shape and (polygon.area < 0.8 * rectangle.area or polygon.interiors)):
        return polygon, [polygon], lambda xz: np.full(len(xz), base + height), "flat"
    corners = np.asarray(rectangle.exterior.coords)[:4]
    edges = np.roll(corners, -1, axis=0) - corners
    lengths = np.linalg.norm(edges, axis=1)
    longest = int(np.argmax(lengths))
    axis = edges[longest] / lengths[longest]
    if tags.get("roof:orientation") == "across":
        axis = np.array([-axis[1], axis[0]])
    normal = np.array([-axis[1], axis[0]])
    centre = corners.mean(axis=0)
    half_width = np.abs((corners - centre) @ normal).max()
    if half_width < 0.35:
        return polygon, [polygon], lambda xz: np.full(len(xz), base + height), "flat"
    roof_height = tagged_metres(tags.get("roof:height"))
    if not 0 < roof_height < height:
        roof_height = min(2.8, max(0.45, half_width * 0.48), height * 0.4)
    eaves = base + height - (roof_height if height_source != "levels" else 0)
    extent = lengths[longest] * 2
    ridge = LineString([centre - extent * axis, centre + extent * axis])
    halves = list(polygons(split(polygon, ridge)))
    if len(halves) < 2:
        return polygon, [polygon], lambda xz: np.full(len(xz), base + height), "flat"

    def add_crossings(ring):
        coords = np.asarray(ring.coords)
        distances = (coords - centre) @ normal
        result = []
        for i, point in enumerate(coords[:-1]):
            result.append(point)
            if distances[i] * distances[i + 1] < 0:
                ratio = distances[i] / (distances[i] - distances[i + 1])
                result.append(point + ratio * (coords[i + 1] - point))
        return result

    outline = Polygon(add_crossings(polygon.exterior), [add_crossings(ring) for ring in polygon.interiors])
    def roof(xz):
        return eaves + roof_height * (1 - np.clip(np.abs((xz - centre) @ normal) / half_width, 0, 1))

    return outline, halves, roof, "tagged_gable" if shape else "estimated_gable"


class MeshLayer:
    def __init__(self):
        self.triangles = []

    def surface(self, polygon, elevation):
        for triangle in shapely.constrained_delaunay_triangles(polygon).geoms:
            xz = np.asarray(shapely.orient_polygons(triangle).exterior.coords)[[0, 2, 1]]
            self.triangles.append(np.column_stack((xz[:, 0], elevation(xz), xz[:, 1])))

    def walls(self, polygon, lower, upper):
        for ring in (polygon.exterior, *polygon.interiors):
            xz = np.asarray(ring.coords)
            bottom = np.column_stack((xz[:, 0], lower(xz), xz[:, 1]))
            top = np.column_stack((xz[:, 0], upper(xz), xz[:, 1]))
            for i in range(len(xz) - 1):
                self.triangles.extend(([bottom[i], top[i], bottom[i+1]], [top[i], top[i+1], bottom[i+1]]))

    def mesh(self, color, *, flat=False):
        vertices = np.asarray(self.triangles).reshape(-1, 3)
        faces = np.arange(len(vertices)).reshape(-1, 3)
        mesh = trimesh.Trimesh(vertices=vertices, faces=faces, process=True)
        mesh.update_faces(mesh.nondegenerate_faces(height=0.0001))
        mesh.remove_unreferenced_vertices()
        if flat:
            mesh.unmerge_vertices()
        mesh.visual.vertex_colors = color
        return mesh


def compose_scene(area, terrain, elements, texture=None):
    width, height = area.size
    limit = box(-width / 2, -height / 2, width / 2, height / 2)
    scene = trimesh.Scene()
    scene.add_geometry(terrain.mesh(texture), node_name="Terrain", geom_name="Terrain")
    colors = {"Roads": [113, 111, 106, 255], "Trails": [200, 164, 113, 255], "Water": [55, 132, 166, 255],
              "Buildings": [203, 181, 152, 255], "Roofs": [139, 103, 82, 255]}
    layers = {name: MeshLayer() for name in colors}
    counts = {name.lower(): 0 for name in layers if name != "Roofs"}
    height_sources = {"height": 0, "levels": 0, "estimated": 0}
    roof_sources = {"flat": 0, "tagged_gable": 0, "estimated_gable": 0}
    offsets = {"Roads": 0.24, "Trails": 0.18, "Water": 0.12}
    points = []
    for feature in elements:
        tags = feature.get("tags", {})
        if feature["type"] == "node":
            if "name" in tags and any(key in tags for key in ("tourism", "historic", "amenity", "natural")):
                x, z = area.project(feature["lon"], feature["lat"])
                if limit.covers(shapely.Point(x, z)):
                    y = float(terrain.elevation(np.array([x, z])))
                    points.append({"name": tags["name"], "x": x, "y": y, "z": z, "osm_id": feature["id"],
                                   "category": tags.get("tourism") or tags.get("natural") or tags.get("historic")
                                   or tags.get("amenity")})
            continue
        if tags.get("building", "no") != "no" or tags.get("building:part", "no") != "no":
            layer = "Buildings"
            geometry = area_geometry(area, feature)
        elif "water" in tags or tags.get("natural") == "water" or tags.get("waterway") == "riverbank":
            layer = "Water"
            geometry = area_geometry(area, feature)
        elif feature["type"] == "way" and ("highway" in tags or "waterway" in tags):
            path = positions(area, feature.get("geometry", []))
            if len(path) < 2 or tags.get("tunnel", "no") not in {"no", "building_passage"}:
                continue
            if "waterway" in tags:
                layer = "Water"
            elif tags["highway"] in {"footway", "path", "steps", "bridleway", "cycleway", "track"}:
                layer = "Trails"
            else:
                layer = "Roads"
            geometry = LineString(path).buffer(path_width(layer, tags) / 2, quad_segs=3)
        else:
            continue
        parts = list(polygons(geometry.intersection(limit)))
        if not parts:
            continue
        counts[layer.lower()] += 1
        if layer == "Buildings":
            metres, source = metre_height(tags)
            height_sources[source] += 1
        for part in parts:
            if layer == "Buildings":
                outline = np.asarray(part.exterior.coords)
                base = float(terrain.elevation(outline).max())
                wall, roof_parts, roof, roof_source = roof_geometry(part, tags, base, metres, source)
                roof_sources[roof_source] += 1
                for roof_part in roof_parts:
                    layers["Roofs"].surface(roof_part, roof)
                layers[layer].walls(wall, lambda xz: terrain.elevation(xz) - 0.3, roof)
            else:
                offset = offsets[layer]
                for fragment in terrain.drape(part):
                    if fragment.area > 1e-6:
                        layers[layer].surface(fragment, lambda xz: terrain.elevation(xz) + offset)
    for name, layer in layers.items():
        if layer.triangles:
            scene.add_geometry(layer.mesh(colors[name], flat=name in {"Buildings", "Roofs"}),
                               node_name=name, geom_name=name)
    if not any(counts.values()):
        raise ValueError("The map extract has no roads, trails, water or buildings within the extent")
    return scene, counts, height_sources, roof_sources, points


def build_world(area: MapRequest, osm: bytes, dem: bytes, source: str, *,
                imagery: bytes | None = None, imagery_source: str | None = None) -> dict:
    elements, osm_format = osm_elements(osm)
    terrain = Terrain(area, dem)
    texture = aerial_texture(imagery, area) if imagery is not None else None
    scene, counts, height_sources, roof_sources, points = compose_scene(area, terrain, elements, texture)
    world_id = f"map-{uuid4().hex}"
    meta = {
        "id": world_id, "title": area.name, "name": area.name, "kind": "map-mesh",
        "created_at": datetime.now(timezone.utc).isoformat(),
        "bbox_wgs84": area.model_dump(exclude={"name", "aerial_imagery"}), "origin_wgs84": list(area.origin),
        "horizontal_m": list(area.size), "origin_elevation_m": terrain.base,
        "axes": "X east, Y up, Z south; metres; approximate local projection",
        "elevation_grid": list(terrain.values.shape), "feature_counts": counts,
        "building_height_sources": height_sources, "roof_geometry_counts": roof_sources, "pois": points[:250],
        "sources": {"osm": source, "osm_license": OSM, "elevation": USGS},
        "quality_notes": ["Bare-earth DEM", "Map-derived geometry with simplified materials",
                          "Road widths and building dimensions use defaults where tags are missing",
                          "Only flat and gabled roofs are modeled; estimated gables are counted separately"],
        "verts": sum(len(mesh.vertices) for mesh in scene.geometry.values()),
        "faces": sum(len(mesh.faces) for mesh in scene.geometry.values()),
    }
    attribution = ATTRIBUTION
    if texture is not None:
        source_name = "USGS / USDA NAIP" if imagery_source == NAIP else "User-supplied orthophoto"
        meta["imagery"] = {"source": imagery_source, "credit": source_name, "pixels": list(texture.size),
                           "metres_per_pixel": [size / pixels for size, pixels in zip(area.size, texture.size)]}
        attribution += f"\nAerial imagery: {source_name}\n"
        if imagery_source == NAIP:
            attribution += f"{NAIP}\n"
        else:
            attribution += "The uploader is responsible for the source imagery's rights and attribution.\n"
        meta["quality_notes"].append("Orthophoto is projected onto the bare-earth terrain; facades use generic materials")
    def embed_metadata(tree):
        tree["scenes"][0]["extras"] = meta
        tree["asset"]["copyright"] = "© OpenStreetMap contributors; elevation courtesy of USGS 3DEP"
        if imagery_source == NAIP:
            tree["asset"]["copyright"] += "; aerial imagery courtesy of USGS / USDA NAIP"
        material_index = len(tree.get("materials", []))
        tree.setdefault("materials", []).append({"name": "Map surface", "pbrMetallicRoughness": {
            "metallicFactor": 0, "roughnessFactor": 0.95,
        }})
        for mesh in tree["meshes"]:
            for primitive in mesh["primitives"]:
                if "material" not in primitive:
                    primitive["material"] = material_index

    ROOT.mkdir(parents=True, exist_ok=True)
    staging = ROOT / f".{world_id}"
    staging.mkdir()
    try:
        model = trimesh.exchange.gltf.export_glb(scene, include_normals=True, tree_postprocessor=embed_metadata)
        manifest = json.dumps(meta, ensure_ascii=False, indent=2)
        (staging / "map.glb").write_bytes(model)
        (staging / "ATTRIBUTION.txt").write_text(attribution, encoding="utf-8")
        with ZipFile(staging / "map-package.zip", "w", ZIP_DEFLATED) as package:
            package.writestr("map.glb", model)
            package.writestr("map-metadata.json", manifest)
            package.writestr("ATTRIBUTION.txt", attribution)
            package.writestr(f"source/openstreetmap.{osm_format}", osm)
            package.writestr("source/usgs-3dep.tiff", dem)
            if imagery is not None:
                package.writestr("source/aerial-imagery.tiff", imagery)
        (staging / "world.json").write_text(manifest, encoding="utf-8")
        staging.rename(ROOT / world_id)
    finally:
        if staging.exists():
            shutil.rmtree(staging)
    return meta


@router.post("", status_code=201)
def create_map_world(area: MapRequest):
    if not BUILD_SLOTS.acquire(blocking=False):
        raise HTTPException(503, "Map workers are busy. Try again shortly.")
    try:
        osm, dem, source = fetch_sources(area)
        imagery = fetch_imagery(area) if area.aerial_imagery else None
        return build_world(area, osm, dem, source, imagery=imagery, imagery_source=NAIP if imagery is not None else None)
    except httpx.HTTPError as exc:
        raise HTTPException(502, "Could not fetch OSM, elevation or aerial imagery. Check coverage and retry.") from exc
    except (ValueError, OSError, shapely.GEOSException) as exc:
        raise HTTPException(422, str(exc)) from exc
    finally:
        BUILD_SLOTS.release()


@router.post("/import", status_code=201)
def import_map_world(area_json: str = Form(...), osm: UploadFile = File(...), dem: UploadFile = File(...),
                     imagery: UploadFile | None = File(None)):
    if not BUILD_SLOTS.acquire(blocking=False):
        raise HTTPException(503, "Map workers are busy. Try again shortly.")
    try:
        area = MapRequest.model_validate_json(area_json)
        osm_bytes, dem_bytes = osm.file.read(24 * 1024**2 + 1), dem.file.read(8 * 1024**2 + 1)
        if len(osm_bytes) > 24 * 1024**2 or len(dem_bytes) > 8 * 1024**2:
            raise HTTPException(413, "OSM extract limit is 24 MiB and elevation TIFF limit is 8 MiB")
        photo = imagery.file.read(MAX_IMAGERY_BYTES + 1) if imagery is not None else None
        if photo is not None and len(photo) > MAX_IMAGERY_BYTES:
            raise HTTPException(413, "Aerial GeoTIFF exceeds 64 MiB")
        return build_world(area, osm_bytes, dem_bytes, "User-supplied OpenStreetMap extract", imagery=photo)
    except ValueError as exc:
        raise HTTPException(422, str(exc)) from exc
    except (OSError, ET.ParseError, KeyError, TypeError, AttributeError, shapely.GEOSException) as exc:
        raise HTTPException(422, "Invalid export. Verify the OSM format, Float32 elevation TIFF and map bounds.") from exc
    finally:
        BUILD_SLOTS.release()


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("bounds", nargs=4, type=float, metavar="W_S_E_N")
    parser.add_argument("--name", required=True)
    parser.add_argument("--osm", type=Path)
    parser.add_argument("--dem", type=Path)
    parser.add_argument("--osm-source", default=OSM)
    parser.add_argument("--imagery", type=Path, help="Import an aerial GeoTIFF matching the requested bounds")
    parser.add_argument("--naip", action="store_true", help="Download NAIP imagery, or mark --imagery as a NAIP export")
    args = parser.parse_args()
    if bool(args.osm) != bool(args.dem):
        parser.error("--osm and --dem must be provided together")
    result = MapRequest(name=args.name, **dict(zip(("west", "south", "east", "north"), args.bounds)))
    sources = (args.osm.read_bytes(), args.dem.read_bytes(), args.osm_source) if args.osm else fetch_sources(result)
    imagery = args.imagery.read_bytes() if args.imagery else fetch_imagery(result) if args.naip else None
    print(json.dumps(build_world(result, *sources, imagery=imagery, imagery_source=NAIP if args.naip else None),
                     ensure_ascii=False))
