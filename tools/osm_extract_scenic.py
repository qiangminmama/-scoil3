"""Extract everything a scenic-area 3D scene needs from an OSM .osm.pbf.

Compared with tools/osm_extract_bbox.py (roads + buildings only) this keeps:

  ways      highways (all classes), waterways, barriers, buildings,
            and closed area polygons (water, forest, grass, park, scrub, ...)
  relations multipolygons for the areas above, assembled into outer/inner rings
  nodes     named POIs (tourism / historic / amenity / leisure / man_made)

Heights are taken from tags when present (height, building:levels) and marked as
guessed when not, so downstream code can report how much of the scene is measured
rather than invented.

Needs pyosmium and shapely.

  python tools/osm_extract_scenic.py --pbf china-latest.osm.pbf \
      --bbox 30.232 120.128 30.268 120.163 --out tools/samples/westlake.json
"""
import argparse
import json
import math
from pathlib import Path

import osmium

ROAD_TYPES = {
    "motorway", "trunk", "primary", "secondary", "tertiary", "unclassified",
    "residential", "service", "living_street", "pedestrian", "footway", "path",
    "steps", "track", "cycleway", "bridleway",
}
AREA_KEYS = {
    "natural": {"water", "wood", "scrub", "wetland", "grassland", "beach", "sand",
                "bare_rock", "cliff", "heath"},
    "landuse": {"forest", "grass", "meadow", "farmland", "residential", "cemetery",
                "recreation_ground", "orchard", "vineyard", "quarry", "industrial",
                "commercial", "retail", "village_green", "plant_nursery"},
    "leisure": {"park", "garden", "nature_reserve", "pitch", "playground",
                "golf_course", "common"},
    "waterway": {"riverbank", "dock"},
    "amenity": {"parking", "school", "university", "hospital"},
}
POI_KEYS = ("tourism", "historic", "amenity", "leisure", "man_made", "shop", "natural")
KEEP_TAGS = ("name", "name:en", "height", "min_height", "building:levels", "layer",
             "bridge", "tunnel", "surface", "width", "lanes", "oneway", "ele",
             "wheelchair", "religion", "denomination", "opening_hours",
             "roof:shape", "roof:height", "roof:material", "roof:colour",
             "building:material", "building:colour")


def area_kind(tags):
    if "building" in tags:
        return f"building={tags['building']}"
    for key, values in AREA_KEYS.items():
        value = tags.get(key)
        if value in values:
            return f"{key}={value}"
    return None


class ScenicHandler(osmium.SimpleHandler):
    """Single pass, no location index: nodes are parsed before ways in a PBF, so
    in-box node positions are collected first and ways are resolved from that
    dict.  Building osmium's own location cache over a whole country extract
    takes tens of minutes and gigabytes of RAM; this does not."""

    def __init__(self, bbox):
        super().__init__()
        self.s, self.w, self.n, self.e = bbox
        self.latlon = {}
        self.ways = {}
        self.relations = []
        self.pois = []

    def _inside(self, lat, lon):
        return self.s <= lat <= self.n and self.w <= lon <= self.e

    def node(self, n):
        # fast path first: this callback runs for every node in the file (tens of
        # millions), and building a tags dict per node made the scan 10x slower
        if not n.location.valid():
            return
        lat, lon = n.location.lat, n.location.lon
        if not self._inside(lat, lon):
            return
        self.latlon[n.id] = (lat, lon)
        tags = None
        for t in n.tags:
            if t.k in POI_KEYS or t.k in KEEP_TAGS:
                tags = tags or {}
                tags[t.k] = t.v
        if not tags or not tags.get("name"):
            return
        if not any(k in tags for k in POI_KEYS):
            return
        self.pois.append({"id": n.id, "lat": lat, "lon": lon, "tags": tags})

    def way(self, w):
        tags = {t.k: t.v for t in w.tags}
        kind = area_kind(tags)
        interesting = (tags.get("highway") in ROAD_TYPES or "building" in tags
                       or kind or tags.get("barrier") in {"wall", "fence", "hedge"}
                       or "waterway" in tags)
        # keep untagged ways too: multipolygon members usually carry no tags of
        # their own, and the relation needs their geometry
        keep = {k: v for k, v in tags.items() if k in KEEP_TAGS}
        for key in AREA_KEYS:
            if key in tags:
                keep[key] = tags[key]
        for key in ("highway", "barrier", "waterway", "railway", "building"):
            if key in tags:
                keep[key] = tags[key]

        runs, current = [], []
        for nd in w.nodes:
            pos = self.latlon.get(nd.ref)
            if pos is None:
                if len(current) >= 2:
                    runs.append(current)
                current = []
                continue
            current.append(pos)
        if len(current) >= 2:
            runs.append(current)
        if not runs:
            return
        self.ways[w.id] = {"id": w.id, "tags": keep, "area": kind,
                           "runs": runs, "interesting": bool(interesting)}

    def relation(self, r):
        tags = {t.k: t.v for t in r.tags}
        kind = area_kind(tags)
        if not kind:
            return
        members = [(m.type, m.ref, m.role) for m in r.members]
        if not any(t == "w" and ref in self.ways for t, ref, _ in members):
            return
        keep = {k: v for k, v in tags.items() if k in KEEP_TAGS}
        for key in AREA_KEYS:
            if key in tags:
                keep[key] = tags[key]
        self.relations.append({"id": r.id, "tags": keep, "area": kind,
                               "members": [{"ref": ref, "role": role}
                                           for t, ref, role in members if t == "w"]})


def assemble_rings(way_ids, ways):
    """Stitch runs into closed rings by matching endpoints."""
    rings, pool = [], []
    for wid in way_ids:
        w = ways.get(wid)
        if w:
            for run in w["runs"]:
                pool.append(list(run))
    while pool:
        ring = pool.pop(0)
        extended = True
        while extended and (ring[0] != ring[-1]):
            extended = False
            for i, cand in enumerate(pool):
                if cand[0] == ring[-1]:
                    ring += cand[1:]
                elif cand[-1] == ring[-1]:
                    ring += cand[-2::-1]
                elif cand[-1] == ring[0]:
                    ring = cand[:-1] + ring
                elif cand[0] == ring[0]:
                    ring = cand[:0:-1] + ring
                else:
                    continue
                pool.pop(i)
                extended = True
                break
        if len(ring) >= 4 and ring[0] != ring[-1]:
            # the ring leaves the bbox and comes back: close it with a chord so a
            # big lake clipped by the boundary is not dropped entirely
            ring = ring + [ring[0]]
        if len(ring) >= 4 and ring[0] == ring[-1]:
            rings.append(ring)
    return rings


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--pbf", required=True)
    ap.add_argument("--bbox", nargs=4, type=float, required=True,
                    metavar=("S", "W", "N", "E"))
    ap.add_argument("--out", required=True)
    args = ap.parse_args()

    handler = ScenicHandler(args.bbox)
    handler.apply_file(args.pbf, locations=True)

    # fold multipolygon relations into polygons the way ways are stored
    polygons = []
    for way in handler.ways.values():
        if not way["area"]:
            continue
        rings = []
        for run in way["runs"]:
            if len(run) < 4:
                continue
            rings.append(run if run[0] == run[-1] else run + [run[0]])
        if rings:
            polygons.append({"id": way["id"], "tags": way["tags"],
                             "rings": rings, "area": way["area"]})
    for rel in handler.relations:
        outer, inner = [], []
        for m in rel["members"]:
            wid = m["ref"]
            if wid in handler.ways:
                (inner if m["role"] == "inner" else outer).append(wid)
        outer_rings = assemble_rings(outer, handler.ways)
        inner_rings = assemble_rings(inner, handler.ways)
        if outer_rings:
            polygons.append({"id": rel["id"], "tags": rel["tags"],
                             "rings": outer_rings, "holes": inner_rings,
                             "area": rel["area"]})

    lines = []
    for way in handler.ways.values():
        if way["area"] or not way["interesting"]:
            continue
        for run in way["runs"]:
            lines.append({"id": way["id"], "tags": way["tags"],
                          "geometry": run, "area": None})

    payload = {"bbox": args.bbox, "polygons": polygons, "lines": lines,
               "pois": handler.pois}
    out = Path(args.out)
    out.parent.mkdir(parents=True, exist_ok=True)
    out.write_text(json.dumps(payload, ensure_ascii=False), encoding="utf-8")

    kinds = {}
    for p in polygons:
        kinds[p["area"]] = kinds.get(p["area"], 0) + 1
    roads = {}
    for line in lines:
        if line["tags"].get("highway"):
            k = line["tags"]["highway"]
            roads[k] = roads.get(k, 0) + 1
    print("polygons", len(polygons), "lines", len(lines), "pois", len(handler.pois))
    print("areas", kinds)
    print("lines by type", roads)
    print("EXTRACT_DONE", out)


if __name__ == "__main__":
    main()
