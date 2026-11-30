"""Cut a bbox out of a .osm.pbf into a smaller .osm.pbf, once.

Scanning a country extract in Python costs ~30 minutes because every node crosses
the Python callback.  Cutting once and then iterating on the small file keeps
later experiments in the seconds-to-minutes range.

The cut file keeps only nodes inside the box, plus ways that touch them and
relations that reference those ways.  Ways crossing the border therefore lose
their outside nodes; tools/osm_extract_scenic.py already splits such ways into
runs, so that is fine, and the file is much smaller.

  python tools/osm_cut_bbox.py --pbf china-latest.osm.pbf \
      --bbox 30.22 120.115 30.28 120.175 --out C:\AI\tmp\osm\westlake.pbf
"""
import argparse
from pathlib import Path

import osmium


class Cutter(osmium.SimpleHandler):
    def __init__(self, bbox, writer):
        super().__init__()
        self.s, self.w, self.n, self.e = bbox
        self.writer = writer
        self.node_ids = set()
        self.way_ids = set()

    def _inside(self, lat, lon):
        return self.s <= lat <= self.n and self.w <= lon <= self.e

    def node(self, n):
        if not n.location.valid():
            return
        if self._inside(n.location.lat, n.location.lon):
            self.node_ids.add(n.id)
            self.writer.add_node(n)

    def way(self, w):
        refs = [nd.ref for nd in w.nodes]
        if not any(r in self.node_ids for r in refs):
            return
        self.way_ids.add(w.id)
        self.writer.add_way(w)

    def relation(self, r):
        if any(m.type == "w" and m.ref in self.way_ids for m in r.members):
            self.writer.add_relation(r)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--pbf", required=True)
    ap.add_argument("--bbox", nargs=4, type=float, required=True, metavar=("S", "W", "N", "E"))
    ap.add_argument("--out", required=True)
    args = ap.parse_args()

    out = Path(args.out)
    out.parent.mkdir(parents=True, exist_ok=True)
    writer = osmium.SimpleWriter(str(out))
    handler = Cutter(args.bbox, writer)
    handler.apply_file(args.pbf, locations=False)
    writer.close()
    print(f"nodes {len(handler.node_ids)}  ways {len(handler.way_ids)}")
    print("CUT_DONE", out, f"{out.stat().st_size / 1e6:.1f} MB")


if __name__ == "__main__":
    main()
