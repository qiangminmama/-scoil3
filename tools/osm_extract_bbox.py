"""Cut a lat/lon box out of a Geofabrik .osm.pbf and write Overpass-style JSON.

The output has the same shape as an Overpass `out geom` response, so it feeds
straight into tools/osm_blockout_demo.py via --osm.  Only highways and
buildings are kept, the same filter the Overpass query uses.

Needs pyosmium:  pip install osmium

Usage
  python tools/osm_extract_bbox.py --pbf C:\AI\tmp\osm\florida-latest.osm.pbf \
      --bbox 25.7800 -80.1410 25.7850 -80.1340 --out tools/samples/miami_block.json
"""
import argparse
import json
from pathlib import Path

import osmium

ROAD_TYPES = {"primary", "secondary", "tertiary", "residential", "service"}


class BoxHandler(osmium.SimpleHandler):
    def __init__(self, bbox):
        super().__init__()
        self.s, self.w, self.n, self.e = bbox
        self.elements = []

    def _in_box(self, lat, lon):
        return self.s <= lat <= self.n and self.w <= lon <= self.e

    def way(self, w):
        tags = {t.k: t.v for t in w.tags}
        is_road = tags.get("highway") in ROAD_TYPES
        is_building = "building" in tags
        if not (is_road or is_building):
            return
        geom = []
        for n in w.nodes:
            if not n.location.valid():
                return
            geom.append({"lat": n.location.lat, "lon": n.location.lon})
        if not geom:
            return
        if not any(self._in_box(p["lat"], p["lon"]) for p in geom):
            return
        self.elements.append({"type": "way", "id": w.id, "tags": tags, "geometry": geom})


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--pbf", required=True)
    ap.add_argument("--bbox", nargs=4, type=float, required=True,
                    metavar=("S", "W", "N", "E"))
    ap.add_argument("--out", required=True)
    args = ap.parse_args()

    h = BoxHandler(args.bbox)
    h.apply_file(args.pbf, locations=True)

    out = Path(args.out)
    out.parent.mkdir(parents=True, exist_ok=True)
    out.write_text(json.dumps({"elements": h.elements}, ensure_ascii=False), encoding="utf-8")
    roads = sum(1 for e in h.elements if "highway" in e["tags"])
    buildings = sum(1 for e in h.elements if "building" in e["tags"])
    print(f"ways in box: {len(h.elements)} (roads {roads}, buildings {buildings})")
    print("EXTRACT_DONE", out)


if __name__ == "__main__":
    main()
