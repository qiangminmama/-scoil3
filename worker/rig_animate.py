"""Attach procedural preset animations to a rigged GLB.

Runs inside the UniRig Blender environment (bpy available):
    python rig_animate.py --input rigged.glb --output animated.glb

Joint names produced by UniRig are generic (bone_0, bone_1, ...), so the
presets animate the armature node (root motion) and child bones with small
procedural offsets instead of assuming humanoid bone semantics.
"""

from __future__ import annotations

import argparse
import math
import os
import sys

import bpy


def parse_args() -> argparse.Namespace:
    argv = sys.argv[sys.argv.index("--") + 1:] if "--" in sys.argv else sys.argv[1:]
    parser = argparse.ArgumentParser()
    parser.add_argument("--input", required=True)
    parser.add_argument("--output", required=True)
    return parser.parse_args(argv)


def reset_scene() -> None:
    bpy.ops.wm.read_factory_settings(use_empty=True)


def _clear_pose(arm) -> None:
    for pb in arm.pose.bones:
        pb.location = (0.0, 0.0, 0.0)
        pb.rotation_mode = "XYZ"
        pb.rotation_euler = (0.0, 0.0, 0.0)
        pb.scale = (1.0, 1.0, 1.0)
    arm.location = (0.0, 0.0, 0.0)
    arm.rotation_mode = "XYZ"
    arm.rotation_euler = (0.0, 0.0, 0.0)
    arm.scale = (1.0, 1.0, 1.0)


def _key_arm(arm, frame: int) -> None:
    arm.keyframe_insert("location", frame=frame)
    arm.keyframe_insert("rotation_euler", frame=frame)
    arm.keyframe_insert("scale", frame=frame)


def _key_bones(arm, frame: int, bones) -> None:
    for pb in bones:
        pb.keyframe_insert("rotation_euler", frame=frame)


def build_action(arm, bones, name: str, frames: int, fps: int, apply_pose) -> bpy.types.Action:
    if arm.animation_data is None:
        arm.animation_data_create()
    action = bpy.data.actions.new(name)
    action.use_fake_user = True
    arm.animation_data.action = action
    for f in range(frames + 1):
        t = f / fps
        _clear_pose(arm)
        apply_pose(t, frames / fps)
        _key_arm(arm, f)
        _key_bones(arm, f, bones)
    for fc in action.fcurves:
        for kp in fc.keyframe_points:
            kp.interpolation = "BEZIER"
        if name in {"turn"}:
            for kp in fc.keyframe_points:
                kp.interpolation = "LINEAR"
    arm.animation_data.action = None
    return action


def main() -> int:
    args = parse_args()
    reset_scene()
    bpy.ops.import_scene.gltf(filepath=args.input)

    armatures = [o for o in bpy.data.objects if o.type == "ARMATURE"]
    meshes = [o for o in bpy.data.objects if o.type == "MESH"]
    if not armatures:
        print("rig_animate: no armature in input", flush=True)
        return 2
    arm = armatures[0]
    # Model height drives the motion amplitude, so scaled assets look right.
    height = 1.0
    if meshes:
        corners = [mesh.matrix_world @ __import__("mathutils").Vector(c) for mesh in meshes for c in mesh.bound_box]
        zs = [c.z for c in corners]
        height = max(1e-4, max(zs) - min(zs))

    children = [pb for pb in arm.pose.bones if pb.parent is not None]
    amp = height

    def idle(t, dur):
        # Breathing bob plus a subtle nose-down tilt.
        phase = 2 * math.pi * t / dur
        arm.location.z = 0.012 * amp * math.sin(phase)
        arm.rotation_euler.x = math.radians(1.5) * math.sin(phase + math.pi / 3)
        for i, pb in enumerate(children):
            pb.rotation_euler.x = math.radians(1.2) * math.sin(phase + i * 0.9)

    def sway(t, dur):
        phase = 2 * math.pi * t / dur
        arm.rotation_euler.y = math.radians(5.0) * math.sin(phase)
        arm.rotation_euler.z = math.radians(3.0) * math.sin(phase * 2)
        for i, pb in enumerate(children):
            pb.rotation_euler.z = math.radians(2.5) * math.sin(phase + i * 0.6)

    def bounce(t, dur):
        phase = 2 * math.pi * t / dur
        hop = abs(math.sin(phase))
        arm.location.z = 0.06 * amp * hop
        # Squash on landing, stretch on take-off.
        stretch = 1.0 + 0.04 * (1.0 - hop)
        arm.scale = (1.0 / math.sqrt(stretch), 1.0 / math.sqrt(stretch), stretch)

    def turn(t, dur):
        arm.rotation_euler.z = 2 * math.pi * t / dur

    def wave(t, dur):
        phase = 2 * math.pi * t / dur
        for i, pb in enumerate(children):
            side = 1.0 if i % 2 == 0 else -1.0
            pb.rotation_euler.x = math.radians(8.0) * side * math.sin(phase * 2 + i * 0.8)
            pb.rotation_euler.z = math.radians(4.0) * side * math.sin(phase + i * 0.5)
        arm.rotation_euler.y = math.radians(2.0) * math.sin(phase)

    fps = 24
    specs = [
        ("idle", 2.0, idle),
        ("sway", 2.0, sway),
        ("bounce", 1.2, bounce),
        ("turn", 4.0, turn),
        ("wave", 1.6, wave),
    ]
    actions = []
    for name, seconds, fn in specs:
        actions.append(build_action(arm, children, name, int(seconds * fps), fps, fn))

    # glTF exporter in ACTIONS mode exports each action as a named animation.
    # Stash them on NLA tracks so they survive even without an active action.
    if arm.animation_data is None:
        arm.animation_data_create()
    for action in actions:
        track = arm.animation_data.nla_tracks.new()
        track.name = action.name
        strip = track.strips.new(action.name, int(action.frame_range[0]), action)
        strip.name = action.name
        track.mute = True

    _clear_pose(arm)
    for pb in arm.pose.bones:
        pb.rotation_mode = "QUATERNION"

    bpy.ops.export_scene.gltf(
        filepath=args.output,
        export_format="GLB",
        export_animations=True,
        export_animation_mode="ACTIONS",
        export_nla_strips=True,
        export_bake_animation=False,
        export_optimize_animation_size=True,
        use_selection=False,
    )
    print(f"rig_animate: wrote {args.output} actions={[a.name for a in actions]}", flush=True)
    return 0


if __name__ == "__main__":
    code = main()
    # bpy's module teardown can segfault on exit; the GLB is already flushed.
    sys.stdout.flush()
    sys.stderr.flush()
    os._exit(code)
