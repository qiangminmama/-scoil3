"""Render a textured GLB to images with a software rasteriser (numpy only).

The GPU host has no display and this workstation has no offscreen GL renderer
installed, so the mesh is rasterised directly: perspective projection, a
z-buffer for occlusion, barycentric interpolation of UVs, and a nearest-texel
lookup into the embedded atlas. Shading is Lambertian on the face normal with
an ambient term, so surface relief stays readable.

Usage:
    python tools/mvs/render_glb.py <mesh.glb> <out.jpg> [--size 420] [--angles 0,60,120,180,240,300]
"""

from __future__ import annotations

import argparse
from pathlib import Path

import numpy as np
import trimesh
from PIL import Image


def largest_component(faces: np.ndarray, vertices: np.ndarray) -> np.ndarray:
    """Face indices of the biggest connected component.

    Connectivity is computed on welded positions, not raw indices: texture
    baking duplicates vertices along every UV seam, so index-based adjacency
    reports thousands of spurious fragments on a mesh the pipeline itself
    counts as a couple of dozen. trimesh.split() is avoided because hashing
    its cache ran out of memory on this model.
    """
    # Weld by quantised position; the tolerance is relative to the model size.
    scale = float(np.abs(vertices).max()) or 1.0
    quantised = np.round(vertices / (scale * 1e-6)).astype(np.int64)
    _, welded = np.unique(quantised, axis=0, return_inverse=True)
    welded_faces = welded[faces]

    parent = np.arange(welded.max() + 1, dtype=np.int64)

    def find(node: int) -> int:
        root = node
        while parent[root] != root:
            root = parent[root]
        while parent[node] != root:          # path compression
            parent[node], node = root, parent[node]
        return root

    for a, b in ((0, 1), (1, 2), (2, 0)):
        for left, right in zip(welded_faces[:, a], welded_faces[:, b]):
            root_left, root_right = find(int(left)), find(int(right))
            if root_left != root_right:
                parent[root_right] = root_left

    roots = np.array([find(int(v)) for v in welded_faces[:, 0]], dtype=np.int64)
    labels, counts = np.unique(roots, return_counts=True)
    biggest = labels[np.argmax(counts)]
    print(f"components: {len(labels)}, largest holds {counts.max()} of {len(faces)} faces "
          f"({counts.max() / len(faces) * 100:.1f}%)", flush=True)
    return np.flatnonzero(roots == biggest)


def load(path: Path, component: str = "all") -> tuple[np.ndarray, np.ndarray, np.ndarray | None, np.ndarray | None]:
    """Return vertices, faces, per-vertex UVs and the texture as an array.

    ``component="largest"`` keeps only the biggest connected component. These
    reconstructions carry scattered fragments far from the subject (this one
    has 23 components, the largest holding 35% of the faces), and those
    outliers otherwise dominate the bounding sphere used for framing.
    """
    mesh = trimesh.load(str(path), force="mesh", process=False)
    vertices = np.asarray(mesh.vertices, dtype=np.float64)
    faces = np.asarray(mesh.faces, dtype=np.int64)
    uv = getattr(mesh.visual, "uv", None)
    uv = np.asarray(uv, dtype=np.float64) if uv is not None else None

    texture = None
    material = getattr(mesh.visual, "material", None)
    image = getattr(material, "image", None) if material is not None else None
    if image is None and material is not None:
        image = getattr(material, "baseColorTexture", None)
    if image is not None:
        texture = np.asarray(image.convert("RGB"), dtype=np.float32) / 255.0

    if component == "largest":
        faces = faces[largest_component(faces, vertices)]
    return vertices, faces, uv, texture


def view_matrix(eye: np.ndarray, target: np.ndarray, up: np.ndarray) -> np.ndarray:
    forward = target - eye
    forward /= np.linalg.norm(forward)
    right = np.cross(forward, up)
    norm = np.linalg.norm(right)
    if norm < 1e-9:                      # looking straight along `up`
        right = np.array([1.0, 0.0, 0.0])
    else:
        right /= norm
    true_up = np.cross(right, forward)
    rotation = np.stack([right, true_up, forward])
    return rotation, rotation @ (-eye)


def render(vertices, faces, uv, texture, angle_deg, elevation_deg, size, zoom=1.0):
    """Rasterise one view and return an HxWx3 float image."""
    # Frame on the vertices actually drawn, so dropping components reframes too.
    used = vertices[np.unique(faces)]
    centre = np.median(used, axis=0)
    distances = np.linalg.norm(used - centre, axis=1)
    # A percentile, not the maximum: a handful of stray vertices should not
    # push the camera back and shrink the subject to a few pixels.
    radius = float(np.percentile(distances, 97))
    if radius <= 0:
        radius = 1.0

    azimuth = np.radians(angle_deg)
    elevation = np.radians(elevation_deg)
    distance = radius * 2.6 / max(zoom, 1e-3)
    eye = centre + distance * np.array([
        np.cos(elevation) * np.sin(azimuth),
        np.sin(elevation),
        np.cos(elevation) * np.cos(azimuth),
    ])
    rotation, translation = view_matrix(eye, centre, np.array([0.0, 1.0, 0.0]))

    camera = vertices @ rotation.T + translation      # +Z points into the scene
    focal = size / (2.0 * np.tan(np.radians(30.0)))
    depth = camera[:, 2]
    safe = np.where(np.abs(depth) < 1e-9, 1e-9, depth)
    screen = np.empty((len(vertices), 2))
    screen[:, 0] = camera[:, 0] / safe * focal + size / 2.0
    screen[:, 1] = -camera[:, 1] / safe * focal + size / 2.0

    # Face normals in camera space drive the shading term.
    tri = camera[faces]
    normals = np.cross(tri[:, 1] - tri[:, 0], tri[:, 2] - tri[:, 0])
    lengths = np.linalg.norm(normals, axis=1, keepdims=True)
    normals = normals / np.where(lengths < 1e-12, 1.0, lengths)
    light = np.array([0.35, 0.55, -0.75])
    light /= np.linalg.norm(light)
    shade = 0.35 + 0.65 * np.clip(-normals @ light, 0.0, 1.0)

    image = np.zeros((size, size, 3), dtype=np.float32)
    zbuffer = np.full((size, size), np.inf, dtype=np.float64)

    p0, p1, p2 = screen[faces[:, 0]], screen[faces[:, 1]], screen[faces[:, 2]]
    z0, z1, z2 = depth[faces[:, 0]], depth[faces[:, 1]], depth[faces[:, 2]]
    # Draw far faces first so the z-buffer test resolves fewer times.
    order = np.argsort(-(z0 + z1 + z2))

    tex_h, tex_w = (texture.shape[0], texture.shape[1]) if texture is not None else (0, 0)
    face_uv = uv[faces] if uv is not None else None

    for index in order:
        if z0[index] <= 0 or z1[index] <= 0 or z2[index] <= 0:
            continue                                   # behind the camera
        a, b, c = p0[index], p1[index], p2[index]
        min_x = max(int(np.floor(min(a[0], b[0], c[0]))), 0)
        max_x = min(int(np.ceil(max(a[0], b[0], c[0]))), size - 1)
        min_y = max(int(np.floor(min(a[1], b[1], c[1]))), 0)
        max_y = min(int(np.ceil(max(a[1], b[1], c[1]))), size - 1)
        if min_x > max_x or min_y > max_y:
            continue
        area = (b[0] - a[0]) * (c[1] - a[1]) - (c[0] - a[0]) * (b[1] - a[1])
        if abs(area) < 1e-12:
            continue

        ys, xs = np.mgrid[min_y:max_y + 1, min_x:max_x + 1]
        px = xs + 0.5
        py = ys + 0.5
        w0 = ((b[0] - px) * (c[1] - py) - (c[0] - px) * (b[1] - py)) / area
        w1 = ((c[0] - px) * (a[1] - py) - (a[0] - px) * (c[1] - py)) / area
        w2 = 1.0 - w0 - w1
        inside = (w0 >= 0) & (w1 >= 0) & (w2 >= 0)
        if not inside.any():
            continue

        # Perspective-correct interpolation needs 1/z weights.
        inv = w0 / z0[index] + w1 / z1[index] + w2 / z2[index]
        inv = np.where(np.abs(inv) < 1e-12, 1e-12, inv)
        z = 1.0 / inv
        closer = inside & (z < zbuffer[min_y:max_y + 1, min_x:max_x + 1])
        if not closer.any():
            continue

        if face_uv is not None and texture is not None:
            ua, ub, uc = face_uv[index]
            u = (w0 / z0[index] * ua[0] + w1 / z1[index] * ub[0] + w2 / z2[index] * uc[0]) * z
            v = (w0 / z0[index] * ua[1] + w1 / z1[index] * ub[1] + w2 / z2[index] * uc[1]) * z
            tx = np.clip((u % 1.0) * (tex_w - 1), 0, tex_w - 1).astype(np.int32)
            ty = np.clip((1.0 - (v % 1.0)) * (tex_h - 1), 0, tex_h - 1).astype(np.int32)
            colour = texture[ty, tx]
        else:
            colour = np.full(w0.shape + (3,), 0.72, dtype=np.float32)

        colour = colour * shade[index]
        region = image[min_y:max_y + 1, min_x:max_x + 1]
        region[closer] = colour[closer]
        zregion = zbuffer[min_y:max_y + 1, min_x:max_x + 1]
        zregion[closer] = z[closer]

    return image


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("mesh", type=Path)
    parser.add_argument("output", type=Path)
    parser.add_argument("--size", type=int, default=420)
    parser.add_argument("--angles", default="0,45,90,135,180,225,270,315")
    parser.add_argument("--elevation", type=float, default=12.0)
    parser.add_argument("--columns", type=int, default=4)
    parser.add_argument("--component", choices=("all", "largest"), default="all")
    parser.add_argument("--zoom", type=float, default=1.0)
    args = parser.parse_args()

    vertices, faces, uv, texture = load(args.mesh, args.component)
    print(f"mesh: {len(vertices)} vertices, {len(faces)} faces, "
          f"uv={'yes' if uv is not None else 'no'}, "
          f"texture={'x'.join(map(str, texture.shape[:2])) if texture is not None else 'none'}",
          flush=True)

    angles = [float(a) for a in args.angles.split(",")]
    tiles = []
    for angle in angles:
        tile = render(vertices, faces, uv, texture, angle, args.elevation, args.size, args.zoom)
        tiles.append((angle, (np.clip(tile, 0, 1) * 255).astype(np.uint8)))
        covered = float((tile.sum(axis=2) > 0).mean())
        print(f"  angle {angle:5.1f} deg rendered, {covered*100:.1f}% of frame covered", flush=True)

    columns = max(1, args.columns)
    rows = (len(tiles) + columns - 1) // columns
    sheet = Image.new("RGB", (columns * args.size, rows * args.size), (16, 18, 24))
    for index, (angle, tile) in enumerate(tiles):
        sheet.paste(Image.fromarray(tile), ((index % columns) * args.size, (index // columns) * args.size))
    args.output.parent.mkdir(parents=True, exist_ok=True)
    sheet.save(args.output, quality=92)
    print(f"wrote {args.output} ({args.output.stat().st_size} bytes)")


if __name__ == "__main__":
    main()
