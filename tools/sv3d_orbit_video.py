"""Build a looping orbit preview (GIF + MP4 when ffmpeg exists) from SV3D frames.

  python tools/sv3d_orbit_video.py --frames D:/AI/tmp/sv3d_576 --out D:/AI/tmp/sv3d_576
"""
import argparse
import shutil
import subprocess
from pathlib import Path

from PIL import Image


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--frames", required=True)
    ap.add_argument("--out", default="")
    ap.add_argument("--size", type=int, default=384)
    ap.add_argument("--ms", type=int, default=140)
    args = ap.parse_args()

    root = Path(args.frames)
    out = Path(args.out) if args.out else root
    files = sorted(root.glob("frame_*.png"))
    if not files:
        raise SystemExit(f"no frames in {root}")

    imgs = [Image.open(f).convert("RGB").resize((args.size, args.size), Image.LANCZOS) for f in files]
    gif = out / "orbit.gif"
    imgs[0].save(gif, save_all=True, append_images=imgs[1:], duration=args.ms, loop=0, optimize=True)
    print("wrote", gif, f"{gif.stat().st_size / 1e6:.1f} MB", flush=True)

    ffmpeg = shutil.which("ffmpeg")
    if ffmpeg:
        mp4 = out / "orbit.mp4"
        pattern = str(root / "frame_%02d.png")
        cmd = [ffmpeg, "-y", "-framerate", str(round(1000 / args.ms, 2)), "-i", pattern,
               "-vf", f"scale={args.size}:{args.size}", "-pix_fmt", "yuv420p", "-loop", "0", str(mp4)]
        r = subprocess.run(cmd, capture_output=True, text=True)
        print("ffmpeg", "ok" if r.returncode == 0 else r.stderr[-300:], mp4 if r.returncode == 0 else "", flush=True)
    else:
        print("ffmpeg not found; gif only", flush=True)
    print("VIDEO_DONE", flush=True)


if __name__ == "__main__":
    main()
