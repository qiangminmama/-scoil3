"""Render a clean 3D thumbnail of a GLB with headless Blender.

    blender -b --python render_thumb.py -- --input mesh.glb --output thumb.png [--size 640]
"""

from __future__ import annotations

import argparse
import math
import sys

import bpy
from mathutils import Vector


def parse_args():
    argv = sys.argv[sys.argv.index("--") + 1:] if "--" in sys.argv else sys.argv[1:]
    parser = argparse.ArgumentParser()
    parser.add_argument("--input", required=True)
    parser.add_argument("--output", required=True)
    parser.add_argument("--size", type=int, default=640)
    return parser.parse_args(argv)


def main() -> int:
    args = parse_args()
    bpy.ops.wm.read_factory_settings(use_empty=True)
    bpy.ops.import_scene.gltf(filepath=args.input)

    meshes = [o for o in bpy.context.scene.objects if o.type == "MESH"]
    if not meshes:
        print("render_thumb: no mesh object in GLB")
        return 2

    # World-space bounds of the imported model.
    mins = Vector((1e9, 1e9, 1e9))
    maxs = Vector((-1e9, -1e9, -1e9))
    for obj in meshes:
        for corner in obj.bound_box:
            p = obj.matrix_world @ Vector(corner)
            mins = Vector((min(mins.x, p.x), min(mins.y, p.y), min(mins.z, p.z)))
            maxs = Vector((max(maxs.x, p.x), max(maxs.y, p.y), max(maxs.z, p.z)))
    center = (mins + maxs) / 2
    size = maxs - mins
    radius = max(size.x, size.y, size.z, 1e-4) * 0.5

    scene = bpy.context.scene
    camera_data = bpy.data.cameras.new("ThumbCam")
    camera_data.lens = 50
    camera = bpy.data.objects.new("ThumbCam", camera_data)
    scene.collection.objects.link(camera)

    # Three-quarter view: slightly above, front-right of the model.
    direction = Vector((1.0, -1.15, 0.55)).normalized()
    distance = radius * 3.4
    camera.location = center + direction * distance
    look = (center - camera.location).normalized()
    camera.rotation_euler = look.to_track_quat("-Z", "Y").to_euler()
    scene.camera = camera

    # Soft studio lighting: key sun + rim area + gentle world fill.
    sun_data = bpy.data.lights.new("Key", "SUN")
    sun_data.energy = 3.2
    sun_data.angle = math.radians(12)
    sun = bpy.data.objects.new("Key", sun_data)
    sun.rotation_euler = (math.radians(52), math.radians(8), math.radians(38))
    scene.collection.objects.link(sun)

    fill_data = bpy.data.lights.new("Fill", "AREA")
    fill_data.energy = 220 * radius * radius
    fill_data.size = radius * 2.2
    fill = bpy.data.objects.new("Fill", fill_data)
    fill.location = center + Vector((-radius * 2.2, -radius * 1.4, radius * 1.2))
    fill.rotation_euler = (center - fill.location).normalized().to_track_quat("-Z", "Y").to_euler()
    scene.collection.objects.link(fill)

    world = bpy.data.worlds.new("ThumbWorld")
    scene.world = world
    world.use_nodes = True
    bg = world.node_tree.nodes.get("Background")
    if bg is not None:
        bg.inputs[0].default_value = (0.035, 0.045, 0.07, 1.0)
        bg.inputs[1].default_value = 1.1

    scene.render.engine = "CYCLES"
    scene.cycles.device = "CPU"
    scene.cycles.samples = 24
    scene.cycles.use_denoising = True
    scene.cycles.max_bounces = 4
    scene.render.resolution_x = args.size
    scene.render.resolution_y = args.size
    scene.render.resolution_percentage = 100
    scene.render.film_transparent = False
    scene.render.image_settings.file_format = "PNG"
    scene.render.filepath = args.output
    try:
        scene.view_settings.view_transform = "AgX"
    except Exception:
        pass
    bpy.ops.render.render(write_still=True)
    print("render_thumb: wrote", args.output)
    return 0


if __name__ == "__main__":
    code = main()
    sys.stdout.flush()
    sys.stderr.flush()
    # bpy teardown can segfault in headless mode; the PNG is already flushed.
    import os
    os._exit(code)
