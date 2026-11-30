"""Recover files from a truncated zip by walking local file headers.

The gerrard-hall.zip download was cut short (no central directory), but every
local header is intact, so the individual images can still be extracted.
"""
import argparse
import struct
import zipfile
import zlib
from pathlib import Path


def entries(path):
    f = open(path, "rb")
    size = f.seek(0, 2)
    off = 0
    while off < size:
        f.seek(off)
        hdr = f.read(30)
        if len(hdr) < 30 or hdr[:4] != b"PK\x03\x04":
            return
        (_ver, flag, method, _t, _d, crc, csize, usize, nlen, elen) = struct.unpack("<HHHHHIIIHH", hdr[4:30])
        name = f.read(nlen).decode("utf-8", "replace")
        data_off = off + 30 + nlen + elen
        if data_off + csize > size:
            return
        yield name, data_off, csize, usize, method
        off = data_off + csize


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--zip", required=True)
    ap.add_argument("--out", required=True)
    ap.add_argument("--ext", default=".jpg,.jpeg,.png")
    ap.add_argument("--limit", type=int, default=0)
    args = ap.parse_args()

    exts = tuple(e.strip().lower() for e in args.ext.split(","))
    out = Path(args.out)
    out.mkdir(parents=True, exist_ok=True)
    f = open(args.zip, "rb")
    n = 0
    for name, off, csize, usize, method in entries(args.zip):
        if not name.lower().endswith(exts):
            continue
        if args.limit and n >= args.limit:
            break
        f.seek(off)
        raw = f.read(csize)
        if method == 8:
            raw = zlib.decompressobj(-15).decompress(raw)
        elif method != 0:
            continue
        dst = out / Path(name).name
        dst.write_bytes(raw)
        n += 1
        print(f"{dst.name} {len(raw)}", flush=True)
    print("EXTRACTED", n)


if __name__ == "__main__":
    main()
