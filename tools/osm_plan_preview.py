"""Render the extracted OSM features as a lightweight top-down audit image."""
import argparse
import json
import math
from pathlib import Path

import numpy as np
from PIL import Image, ImageDraw, ImageFont


AREA_COLOURS = {
    "natural=water": (49, 112, 146),
    "waterway=riverbank": (49, 112, 146),
    "natural=wood": (83, 119, 75),
    "landuse=forest": (75, 111, 68),
    "natural=scrub": (116, 137, 81),
    "landuse=grass": (143, 160, 101),
    "natural=grassland": (143, 160, 101),
    "leisure=park": (112, 151, 92),
    "leisure=garden": (124, 160, 103),
    "landuse=residential": (190, 183, 166),
    "landuse=commercial": (187, 177, 160),
}
ROAD_WIDTH = {
    "trunk": 7, "primary": 6, "secondary": 4, "tertiary": 3,
    "residential": 2, "unclassified": 2, "service": 1,
    "pedestrian": 2, "footway": 1, "cycleway": 1, "path": 1, "steps": 1,
}


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--osm", required=True)
    ap.add_argument("--out", required=True)
    ap.add_argument("--width", type=int, default=1400)
    ap.add_argument("--height", type=int, default=1400)
    args = ap.parse_args()

    data = json.loads(Path(args.osm).read_text(encoding="utf-8"))
    south, west, north, east = data["bbox"]
    width, height = args.width, args.height
    pad, header = 24, 76
    aspect = ((east - west) * math.cos(math.radians((north + south) / 2))) / (north - south)
    map_w = width - 2 * pad
    map_h = int(map_w / aspect)
    if map_h > height - header - pad:
        map_h = height - header - pad
        map_w = int(map_h * aspect)
    left = (width - map_w) // 2
    top = header + (height - header - map_h) // 2
    right, bottom = left + map_w, top + map_h

    def xy(lat, lon):
        x = left + (lon - west) / (east - west) * map_w
        y = bottom - (lat - south) / (north - south) * map_h
        return int(round(x)), int(round(y))

    img = Image.new("RGB", (width, height), (31, 36, 34))
    draw = ImageDraw.Draw(img)
    draw.rectangle([left, top, right, bottom], fill=(112, 126, 92))

    # Large land-use/water patches.
    for item in data["polygons"]:
        area = item.get("area") or ""
        colour = AREA_COLOURS.get(area)
        if colour is None:
            continue
        for ring in item["rings"]:
            pts = [xy(lat, lon) for lat, lon in ring]
            if len(pts) >= 3:
                draw.polygon(pts, fill=colour)

    # Roads on top of the land-use polygons.
    for line in data["lines"]:
        cls = line["tags"].get("highway")
        if cls not in ROAD_WIDTH:
            continue
        pts = [xy(lat, lon) for lat, lon in line["geometry"]]
        if len(pts) >= 2:
            c = (218, 209, 187) if cls in ("primary", "secondary", "tertiary", "trunk") else (177, 169, 151)
            draw.line(pts, fill=c, width=ROAD_WIDTH[cls], joint="curve")

    # Building polygons from closed ways and multipolygons.
    buildings = []
    for item in data["polygons"]:
        if item["tags"].get("building"):
            buildings.extend(item["rings"])
    for item in data["lines"]:
        ring = item["geometry"]
        if item["tags"].get("building") and len(ring) >= 4 and ring[0] == ring[-1]:
            buildings.append(ring)
    for ring in buildings:
        pts = [xy(lat, lon) for lat, lon in ring]
        if len(pts) >= 3:
            draw.polygon(pts, fill=(207, 199, 181), outline=(89, 86, 78))

    # Main named POIs, capped for readability.
    pois = [p for p in data["pois"] if p.get("tags", {}).get("name")]
    for p in pois[:300]:
        x, y = xy(p["lat"], p["lon"])
        draw.ellipse((x - 3, y - 3, x + 3, y + 3), fill=(234, 180, 68), outline=(50, 40, 25))

    try:
        font = ImageFont.truetype("C:/Windows/Fonts/arial.ttf", 23)
        small = ImageFont.truetype("C:/Windows/Fonts/arial.ttf", 16)
    except OSError:
        font = small = ImageFont.load_default()
    title = "West Lake · OSM feature audit"
    draw.text((pad, 14), title, fill=(239, 238, 225), font=font)
    road_count = sum(1 for x in data["lines"] if x["tags"].get("highway"))
    draw.text((pad, 47),
              f"{len(buildings):,} building footprints  ·  {road_count:,} road/path segments  ·  "
              f"{len(pois):,} named POIs  ·  {len(data['polygons']):,} polygons",
              fill=(195, 199, 182), font=small)
    draw.rectangle([left, top, right, bottom], outline=(224, 223, 207), width=2)

    out = Path(args.out)
    out.parent.mkdir(parents=True, exist_ok=True)
    img.save(out)
    print("PLAN_PREVIEW_DONE", out, "buildings", len(buildings), "roads", road_count,
          "pois", len(pois))


if __name__ == "__main__":
    main()
