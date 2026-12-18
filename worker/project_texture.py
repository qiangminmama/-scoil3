"""Project the input photo onto a generated GLB's base-colour texture.

Runs inside Blender (headless):
  blender -b --python project_texture.py -- --mesh m.glb --input in.png \
      --mask mask.png --out projected.glb

1. Fit a camera to the input photo by matching rendered silhouettes (IoU).
2. Render the mesh's UV coordinates from that camera (emission + Raw view).
3. Splat the input's subject pixels into the texture atlas at those UVs.
4. Blend over the model's existing base colour (feathered, colour matched).
5. Export a GLB whose base colour texture is the blended result.
"""

import json
import math
import sys
import os
import time

import bmesh
import bpy
import numpy as np
from mathutils import Vector

argv = sys.argv[sys.argv.index("--") + 1:] if "--" in sys.argv else []
opts = {}
for i in range(0, len(argv), 2):
    opts[argv[i].lstrip("-")] = argv[i + 1]

MESH = opts["mesh"]
INPUT = opts["input"]
MASK = opts["mask"]
FIT_MASK = opts.get("fit-mask") or MASK
OUT = opts["out"]
FIT_H = 192
RENDER_PATH = os.path.join(os.path.dirname(os.path.abspath(OUT)), f"fit-{os.getpid()}.exr")


def load_image(path, colorspace=None):
    img = bpy.data.images.load(path, check_existing=False)
    if colorspace:
        img.colorspace_settings.name = colorspace
    width, height = img.size
    pixels = np.empty(width * height * 4, dtype=np.float32)
    img.pixels.foreach_get(pixels)
    return img, pixels.reshape(height, width, 4)


def resize_nearest(array, width, height):
    height0, width0 = array.shape[:2]
    ys = (np.arange(height) * (height0 / height)).astype(int).clip(0, height0 - 1)
    xs = (np.arange(width) * (width0 / width)).astype(int).clip(0, width0 - 1)
    return array[ys][:, xs]


def render_array(width, height):
    scene = bpy.context.scene
    scene.render.resolution_x = width
    scene.render.resolution_y = height
    scene.render.resolution_percentage = 100
    scene.render.film_transparent = True
    scene.render.image_settings.file_format = "OPEN_EXR"
    scene.render.image_settings.color_mode = "RGBA"
    scene.render.image_settings.color_depth = "32"
    scene.render.filepath = RENDER_PATH
    bpy.ops.render.render(write_still=True)
    image = bpy.data.images.get("FaceFixRender")
    if image is None:
        image = bpy.data.images.load(RENDER_PATH, check_existing=False)
        image.name = "FaceFixRender"
        image.colorspace_settings.name = "Non-Color"
    else:
        image.reload()
    buffer = np.empty(width * height * 4, dtype=np.float32)
    image.pixels.foreach_get(buffer)
    return buffer.reshape(height, width, 4)


# ---------------------------------------------------------------- scene setup
T0 = time.time()
bpy.ops.wm.read_factory_settings(use_empty=True)
bpy.ops.import_scene.gltf(filepath=MESH)
print(f"TIMING import {time.time()-T0:.1f}s", flush=True)
meshes = [o for o in bpy.context.scene.objects if o.type == "MESH"]
if not meshes:
    raise SystemExit("no mesh in glb")
for obj in bpy.context.selected_objects:
    obj.select_set(False)
for obj in meshes:
    obj.select_set(True)
bpy.context.view_layer.objects.active = meshes[0]
if len(meshes) > 1:
    bpy.ops.object.join()
obj = bpy.context.view_layer.objects.active
obj.name = "Asset"

corners = [obj.matrix_world @ Vector(c) for c in obj.bound_box]
corners = np.array([[c[0], c[1], c[2]] for c in corners])
center = corners.mean(axis=0)
size = corners.max(axis=0) - corners.min(axis=0)
print("bbox", center.tolist(), size.tolist(), flush=True)

scene = bpy.context.scene
scene.render.engine = "BLENDER_WORKBENCH"
scene.display.shading.light = "FLAT"
scene.display.shading.color_type = "OBJECT"
scene.display.shading.background_type = "VIEWPORT"
scene.display.shading.background_color = (0, 0, 0)
obj.color = (1, 1, 1, 1)

# silhouette fitting only needs the outline: use a decimated copy so the
# 1.5M-face high tier does not re-render the full mesh ~90 times
fit_obj = obj.copy()
fit_obj.data = obj.data.copy()
scene.collection.objects.link(fit_obj)
decimate = fit_obj.modifiers.new("fit-decimate", "DECIMATE")
decimate.ratio = min(1.0, 60_000 / max(1, len(obj.data.polygons)))
fit_obj.color = (1, 1, 1, 1)
bpy.ops.object.select_all(action="DESELECT")
fit_obj.select_set(True)
bpy.context.view_layer.objects.active = fit_obj
bpy.ops.object.modifier_apply(modifier=decimate.name)
print("fit mesh faces", len(fit_obj.data.polygons), flush=True)

camera_data = bpy.data.cameras.new("FitCam")
camera_data.sensor_fit = "HORIZONTAL"
camera = bpy.data.objects.new("FitCam", camera_data)
scene.collection.objects.link(camera)
scene.camera = camera

mask_img, mask_px = load_image(MASK, "Non-Color")
fit_img, fit_px = load_image(FIT_MASK, "Non-Color") if FIT_MASK != MASK else (mask_img, mask_px)
mask_h, mask_w = fit_px.shape[:2]
FIT_W = max(64, round(FIT_H * mask_w / mask_h))
print("fit resolution", FIT_W, FIT_H, flush=True)
mask_fit = resize_nearest((fit_px[:, :, 0] > 0.5).astype(np.float32), FIT_W, FIT_H)
mask_fit = (mask_fit > 0.5)
if mask_fit.sum() < 50:
    raise SystemExit("mask too small")

cover = float(mask_fit.mean())
print("mask cover", cover, flush=True)


def score(cam):
    scene.camera = cam
    data = render_array(FIT_W, FIT_H)
    seen = data[:, :, 3] > 0.5
    inter = np.logical_and(seen, mask_fit).sum()
    union = np.logical_or(seen, mask_fit).sum()
    return inter / max(1, union)


def place(yaw_deg, pitch_deg, lens, dist, offx, offz):
    yaw = math.radians(yaw_deg)
    pitch = math.radians(pitch_deg)
    target = Vector((center[0] + offx, center[1], center[2] + offz))
    direction = Vector((math.cos(pitch) * math.sin(yaw),
                        -math.cos(pitch) * math.cos(yaw),
                        math.sin(pitch)))
    cam = camera
    cam.data.lens = lens
    cam.location = target + direction * dist
    look = target - cam.location
    cam.rotation_mode = "QUATERNION"
    cam.rotation_quaternion = look.to_track_quat("-Z", "Y")
    return cam


height = max(size[2], 1e-3)
T_fit = time.time()
scene.collection.objects.unlink(obj)
best = None
aspect = FIT_W / FIT_H
for yaw in range(0, 360, 45):
    for pitch in (-20, 0, 20):
        for lens in (35, 60):
            hfov = 2 * math.atan(18.0 / lens)
            vfov = 2 * math.atan(18.0 / aspect / lens)
            dist_w = (size[0] / 2) / (0.9 * math.tan(hfov / 2))
            dist_h = (size[2] / 2) / (0.9 * math.tan(vfov / 2))
            base_dist = max(dist_w, dist_h)
            for scale in (0.8, 1.05, 1.3):
                dist = base_dist / scale
                place(yaw, pitch, lens, dist, 0, 0)
                iou = score(camera)
                if best is None or iou > best[0]:
                    best = (iou, yaw, pitch, lens, dist, 0.0, 0.0)
print(f"TIMING fit-coarse {time.time()-T_fit:.1f}s", flush=True)
print("coarse best", best[:5], flush=True)

iou, yaw, pitch, lens, dist, offx, offz = best
# Score and retain a complete camera pose, with a fixed centre per level.
for step, angle in ((0.10, 15), (0.05, 8), (0.025, 4), (0.0125, 2), (0.00625, 1)):
    _, y, p, f, d, x, z = best
    for dy in (-angle, 0, angle):
        for dp in (-angle * 0.65, 0, angle * 0.65):
            for dx in (-1, 0, 1):
                for dz in (-1, 0, 1):
                    pose = ((y + dy) % 360, p + dp, f, d,
                            x + dx * size[0] * step, z + dz * size[2] * step)
                    place(*pose)
                    value = score(camera)
                    if value > best[0]:
                        best = (value, *pose)
    _, y, p, f, d, x, z = best
    for dd in (-2, -1, 1, 2):
        pose = (y, p, f, d * (1 + dd * step), x, z)
        place(*pose)
        value = score(camera)
        if value > best[0]:
            best = (value, *pose)
iou, yaw, pitch, lens, dist, offx, offz = best
place(*best[1:])
iou = score(camera)
print(f"TIMING fit-total {time.time()-T_fit:.1f}s", flush=True)
print("fitted", dict(iou=round(iou, 4), yaw=yaw, pitch=pitch, lens=lens,
                     dist=round(dist, 4), offx=round(offx, 4), offz=round(offz, 4)), flush=True)
scene.collection.objects.link(obj)
bpy.data.objects.remove(fit_obj, do_unlink=True)

# 11/2: render UV coordinates from the fitted camera
uv_name = obj.data.uv_layers[0].name
original_materials = list(obj.data.materials)
base_img = None
base_node = None
for material in original_materials:
    if not material or not material.use_nodes:
        continue
    nodes = material.node_tree.nodes
    bsdf = next((n for n in nodes if n.type == "BSDF_PRINCIPLED"), None)
    if bsdf is not None and bsdf.inputs["Base Color"].links:
        source = bsdf.inputs["Base Color"].links[0].from_node
        if source.type == "TEX_IMAGE" and source.image is not None:
            base_img, base_node = source.image, source
    if base_img is None:
        for node in nodes:
            if node.type == "TEX_IMAGE" and node.image is not None:
                base_img, base_node = node.image, node
                break
    if base_img is not None:
        break
if base_img is None:
    raise SystemExit("no base colour texture found")

uv_node = bpy.data.materials.new("UVEncode")
uv_node.use_nodes = True
nt = uv_node.node_tree
nt.nodes.clear()
uvmap = nt.nodes.new("ShaderNodeUVMap")
uvmap.uv_map = uv_name
emission = nt.nodes.new("ShaderNodeEmission")
outp = nt.nodes.new("ShaderNodeOutputMaterial")
nt.links.new(uvmap.outputs["UV"], emission.inputs["Color"])
nt.links.new(emission.outputs["Emission"], outp.inputs["Surface"])
obj.data.materials.clear()
obj.data.materials.append(uv_node)

scene.render.engine = "CYCLES"
scene.cycles.samples = 1
scene.cycles.use_denoising = False
scene.cycles.device = "CPU"
scene.view_settings.view_transform = "Raw"
scene.view_settings.look = "None"
scene.view_settings.exposure = 0
scene.view_settings.gamma = 1
place(yaw, pitch, lens, dist, offx, offz)
scene.camera = camera

in_img, in_px = load_image(INPUT)
H, W = in_px.shape[:2]
T_uv = time.time()
uv_px = render_array(W, H)
print(f"TIMING uv-render {time.time()-T_uv:.1f}s", flush=True)
print("uv render done", uv_px.shape, flush=True)

mask_full = (mask_px[:, :, 0] > 0.5)
if mask_full.shape != (H, W):
    mask_full = resize_nearest(mask_full.astype(np.float32), W, H) > 0.5
visible = (uv_px[:, :, 3] > 0.5) & mask_full
# Reject mixed UVs at silhouettes and protect faces on full-body transfers.
for axis in (0, 1):
    visible &= np.roll(visible, 1, axis) & np.roll(visible, -1, axis)
visible[[0, -1], :] = False
visible[:, [0, -1]] = False
protected = np.zeros_like(visible)
if opts.get("protect"):
    _, protect_px = load_image(opts["protect"], "Non-Color")
    protected = resize_nearest(protect_px[:, :, 0], W, H) > 0.5
    visible &= ~protected
if not visible.any():
    raise RuntimeError("No usable projection area")
yu, xu = np.nonzero(visible)
u = uv_px[yu, xu, 0]
v = uv_px[yu, xu, 1]
# Blender byte images expose encoded sRGB pixels; EXR renders are linear.
colors = in_px[yu, xu, :3]
print("projected pixels", len(u), flush=True)

# ---------------------------------------------------------------- base texture
T_tex = time.time()
bw, bh = base_img.size
base_px = np.empty((bh, bw, 4), dtype=np.float32)
base_img.pixels.foreach_get(base_px.reshape(-1))
result = base_px.copy()

tx = np.clip((u * bw).astype(int), 0, bw - 1)
ty = np.clip((v * bh).astype(int), 0, bh - 1)
# Limit transfer across strongly mismatched materials (hair/skin, etc).
prior = base_px[ty, tx, :3]
delta = np.max(np.abs(prior - colors), axis=1)
confidence = np.clip((0.68 - delta) / 0.46, 0, 1)
if protected.any():
    # Elliptical falloff beyond the protected core; avoid hard box edges at
    # the shoulders. Distances are measured in source pixels, not atlas pixels.
    py, px = np.nonzero(protected)
    cx, cy = (px.max() + px.min()) / 2, (py.max() + py.min()) / 2
    rx, ry = max(1, np.ptp(px) / 2), max(1, np.ptp(py) / 2)
    t = np.clip((np.hypot((xu - cx) / rx, (yu - cy) / ry) - 1.38) / .60, 0, 1)
    confidence *= t * t * (3 - 2 * t)
colors = prior + (colors - prior) * confidence[:, None]
coverage = np.zeros((bh, bw), dtype=np.float32)

# splat into a small block: at 8K textures one input pixel covers ~8x8 texels,
# so filling the block here avoids repeated whole-atlas dilation passes.
scale = max(bw / W, bh / H)
# A face-only projection covers a few thousand pixels, so it can afford the
# full 1:1 footprint; a full-body projection is capped to stay fast.
visible_count = int(np.count_nonzero(visible))
block = int(min(8, max(1, math.ceil(scale)))) if visible_count < 2_000_000     else int(min(4, max(1, math.ceil(scale))))
half = block // 2
for dy in range(-half, half + 1):
    for dx in range(-half, half + 1):
        yy = np.clip(ty + dy, 0, bh - 1)
        xx = np.clip(tx + dx, 0, bw - 1)
        result[yy, xx, :3] = colors
        coverage[yy, xx] = 1.0

# close remaining pinholes (fewer passes when the splat already covers 1:1)
for _ in range(2 if block < scale else 1):
    grown = coverage.copy()
    grown[1:, :] = np.maximum(grown[1:, :], coverage[:-1, :])
    grown[:-1, :] = np.maximum(grown[:-1, :], coverage[1:, :])
    grown[:, 1:] = np.maximum(grown[:, 1:], coverage[:, :-1])
    grown[:, :-1] = np.maximum(grown[:, :-1], coverage[:, 1:])
    new = (grown > 0.5) & (coverage < 0.5)
    for dy, dx in ((1, 0), (-1, 0), (0, 1), (0, -1)):
        shift_cov = np.zeros_like(coverage)
        if dy == 1:
            shift_cov[1:, :] = coverage[:-1, :]
        elif dy == -1:
            shift_cov[:-1, :] = coverage[1:, :]
        elif dx == 1:
            shift_cov[:, 1:] = coverage[:, :-1]
        else:
            shift_cov[:, :-1] = coverage[:, 1:]
        take = new & (shift_cov > 0.5)
        if take.any():
            shifted = np.zeros_like(result[:, :, :3])
            if dy == 1:
                shifted[1:, :, :] = result[:-1, :, :3]
            elif dy == -1:
                shifted[:-1, :, :] = result[1:, :, :3]
            elif dx == 1:
                shifted[:, 1:, :] = result[:, :-1, :3]
            else:
                shifted[:, :-1, :] = result[:, 1:, :3]
            result[:, :, :3][take] = shifted[take]
            coverage[take] = 1.0
            new = (grown > 0.5) & (coverage < 0.5)


def box_blur_axis(array, axis, radius):
    """Separable box blur via cumulative sums (O(n) instead of roll copies)."""
    moved = np.moveaxis(array, axis, 0)
    pad = [(radius, radius)] + [(0, 0)] * (moved.ndim - 1)
    padded = np.pad(moved, pad, mode="edge")
    cumulative = np.cumsum(padded, axis=0, dtype=np.float32)
    cumulative = np.concatenate([np.zeros_like(cumulative[:1]), cumulative], axis=0)
    width = 2 * radius + 1
    blurred = (cumulative[width:] - cumulative[:-width]) / width
    return np.moveaxis(blurred, 0, axis)


# Smooth only the colour difference, retaining high-frequency surface detail.
# A halo around each tile gives the same filtering at tile boundaries.
radius = max(2, int(round(min(scale, 12))))
new_px = base_px.copy()
for y in range(0, bh, 512):
    for x in range(0, bw, 512):
        if not coverage[y:y+512, x:x+512].any():
            continue
        y0, x0 = max(0, y-radius), max(0, x-radius)
        y1, x1 = min(bh, y+512+radius), min(bw, x+512+radius)
        change = result[y0:y1, x0:x1, :3] - base_px[y0:y1, x0:x1, :3]
        smooth = box_blur_axis(box_blur_axis(change, 0, radius), 1, radius)
        inner = smooth[y-y0:y-y0+512, x-x0:x-x0+512]
        dest = new_px[y:y+512, x:x+512, :3]
        dest += inner * coverage[y:y+512, x:x+512, None]
        np.clip(dest, 0, 1, out=dest)
del result, base_px

out_img = bpy.data.images.new("ProjectedBase", width=bw, height=bh, alpha=True)
out_img.colorspace_settings.name = "sRGB"
out_img.pixels.foreach_set(new_px.reshape(-1))
print(f"TIMING texture {time.time()-T_tex:.1f}s", flush=True)

# ---------------------------------------------------------------- validation
def emission_material(image):
    material = bpy.data.materials.new("EmitCheck")
    material.use_nodes = True
    tree = material.node_tree
    tree.nodes.clear()
    uvmap2 = tree.nodes.new("ShaderNodeUVMap")
    uvmap2.uv_map = uv_name
    texture = tree.nodes.new("ShaderNodeTexImage")
    texture.image = image
    emission2 = tree.nodes.new("ShaderNodeEmission")
    output2 = tree.nodes.new("ShaderNodeOutputMaterial")
    tree.links.new(uvmap2.outputs["UV"], texture.inputs["Vector"])
    tree.links.new(texture.outputs["Color"], emission2.inputs["Color"])
    tree.links.new(emission2.outputs["Emission"], output2.inputs["Surface"])
    return material


def render_basemap(image):
    material = emission_material(image)
    obj.data.materials.clear()
    obj.data.materials.append(material)
    return render_array(W, H)


orig_render = render_basemap(base_img)
new_render = render_basemap(out_img)
def to_srgb(x):
    x = np.clip(x, 0.0, 1.0)
    return np.where(x <= 0.0031308, 12.92 * x, 1.055 * np.power(x, 1 / 2.4) - 0.055)


# Compare all three images in the same colour space. The input is already
# sRGB on byte-backed PNG/JPEG, whereas Cycles returns linear EXR radiance.
if in_img.is_float:
    in_px[:, :, :3] = to_srgb(in_px[:, :, :3])
for rendered in (orig_render, new_render):
    rendered[:, :, :3] = to_srgb(rendered[:, :, :3])
protected_error = float(np.abs(new_render[:, :, :3] - orig_render[:, :, :3])[protected].mean()) if protected.any() else None
os.remove(RENDER_PATH)
orig_mae = float(np.abs(orig_render[:, :, :3] - in_px[:, :, :3])[mask_full].mean())
new_mae = float(np.abs(new_render[:, :, :3] - in_px[:, :, :3])[mask_full].mean())
print(f"VALIDATION mae original={orig_mae:.5f} projected={new_mae:.5f}", flush=True)


def panel(array):
    rgb = array[:, :, :3]
    height = rgb.shape[0]
    width = max(1, round(rgb.shape[1] * 512 / height))
    small = resize_nearest(rgb, width, 512)
    return np.concatenate([small, np.ones((512, width, 1), dtype=np.float32)], axis=2)


strip = np.concatenate([panel(in_px), panel(orig_render), panel(new_render)], axis=1)
compare = bpy.data.images.new("Compare", width=strip.shape[1], height=strip.shape[0], alpha=True)
compare.pixels.foreach_set(strip.reshape(-1))
import os as _os
compare.filepath_raw = _os.path.join(_os.path.dirname(OUT), "projected-compare.png")
compare.file_format = "PNG"
compare.save()

# restore the original material and point it at the blended texture
base_node.image = out_img
obj.data.materials.clear()
for material in original_materials:
    obj.data.materials.append(material)

for image in bpy.data.images:
    if image.name == "ProjectedBase":
        image.pack()

for other in bpy.context.scene.objects:
    other.select_set(other == obj)
bpy.context.view_layer.objects.active = obj
T_exp = time.time()
bpy.ops.export_scene.gltf(filepath=OUT, export_format="GLB", use_selection=True,
                          export_image_format="AUTO")
print(f"TIMING export {time.time()-T_exp:.1f}s", flush=True)
report = dict(metric="srgb-mae-v2", iou=round(iou, 4), yaw=yaw, pitch=pitch, lens=lens, dist=round(dist, 4),
              offx=round(offx, 4), offz=round(offz, 4),
              protected_mae=protected_error, protected_pixels=int(protected.sum()),
              textured_pixels=int(coverage.sum()),
              coverage=round(float(coverage.mean()), 4), texture_size=[bw, bh],
              mae_original=round(orig_mae, 5), mae_projected=round(new_mae, 5))
print("RESULT " + json.dumps(report), flush=True)
