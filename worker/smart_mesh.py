"""Smart Mesh: Blender QuadriFlow quad retopology with automatic UVs and
baked base-colour / ORM / normal maps transferred from the high-poly model.

Usage (inside Blender):
    blender -b --factory-startup --python smart_mesh.py -- \
        --input mvs/mesh.glb --output mvs/smart.glb \
        [--target-faces 12000] [--texture-size 2048] [--max-source-faces 200000]
"""
from __future__ import annotations

import argparse
import json
import math
import pathlib
import sys
import tempfile
import time

import bmesh
import bpy


def parse_args():
    argv = sys.argv[sys.argv.index("--") + 1:] if "--" in sys.argv else sys.argv[1:]
    ap = argparse.ArgumentParser()
    ap.add_argument("--input", required=True)
    ap.add_argument("--output", required=True)
    ap.add_argument("--target-faces", type=int, default=12000)
    ap.add_argument("--texture-size", type=int, default=2048)
    ap.add_argument("--max-source-faces", type=int, default=200000)
    ap.add_argument("--detail", action="store_true")
    return ap.parse_args(argv)


def upstream_image(socket):
    seen = set()
    stack = [l.from_node for l in socket.links]
    while stack:
        node = stack.pop()
        if node in seen:
            continue
        seen.add(node)
        if node.type == "TEX_IMAGE" and node.image is not None:
            return node.image
        for inp in node.inputs:
            for link in inp.links:
                stack.append(link.from_node)
    return None


def main() -> int:
    args = parse_args()
    t0 = time.time()
    inp = pathlib.Path(args.input).resolve()
    out = pathlib.Path(args.output).resolve()
    out.parent.mkdir(parents=True, exist_ok=True)
    tmpdir = pathlib.Path(tempfile.mkdtemp(prefix="smartmesh_", dir=str(out.parent)))

    bpy.ops.wm.read_factory_settings(use_empty=True)
    bpy.ops.import_scene.gltf(filepath=str(inp))
    meshes = [o for o in bpy.context.scene.objects if o.type == "MESH"]
    if not meshes:
        print("smart_mesh: no mesh object")
        return 2
    high = max(meshes, key=lambda o: len(o.data.polygons))
    src_faces = len(high.data.polygons)
    src_mat = high.data.materials[0] if high.data.materials else None

    # Identify source textures from the glTF Principled material.
    base_src = orm_src = normal_src = None
    if src_mat and src_mat.use_nodes:
        bsdf = next((n for n in src_mat.node_tree.nodes if n.type == "BSDF_PRINCIPLED"), None)
        if bsdf:
            base_src = upstream_image(bsdf.inputs["Base Color"])
            orm_src = upstream_image(bsdf.inputs["Metallic"]) or upstream_image(bsdf.inputs["Roughness"])
            normal_src = upstream_image(bsdf.inputs["Normal"])
    print(f"smart_mesh: source faces={src_faces} base={base_src.name if base_src else None} "
          f"orm={orm_src.name if orm_src else None} normal={normal_src.name if normal_src else None}", flush=True)

    # Duplicate the source into the low-poly remesh target.
    low = high.copy()
    low.data = high.data.copy()
    low.name = "SmartMesh"
    low.data.name = "SmartMesh"
    bpy.context.scene.collection.objects.link(low)
    bpy.ops.object.select_all(action="DESELECT")
    low.select_set(True)
    bpy.context.view_layer.objects.active = low

    # The Pixal3D remesh output contains split vertices / tiny surface cracks
    # (and some short edges) which QuadriFlow rejects. Build a clean watertight
    # manifold cage first, keeping the untouched original high-poly mesh as the
    # texture-bake source.
    max_dim = max(low.dimensions) or 1.0
    if args.detail:
        # Keep the original silhouette. Merge UV splits only on the working
        # copy before voxelisation, leaving the texture source untouched.
        import numpy as np
        positions = np.empty(len(low.data.vertices)*3, dtype=np.float32)
        low.data.vertices.foreach_get("co", positions)
        corners = np.empty(len(low.data.loops), dtype=np.int32)
        low.data.loops.foreach_get("vertex_index", corners)
        if len(corners) != len(low.data.polygons)*3:
            raise ValueError("Detail retopology needs triangles")
        verts, inverse = np.unique(positions.reshape(-1,3),axis=0,return_inverse=True)
        faces = inverse.reshape(-1)[corners].reshape(-1,3)
        cage = bpy.data.meshes.new("WeldedCage")
        cage.from_pydata(verts.tolist(), [], faces.tolist())
        cage.update()
        low.data = cage
        del verts, inverse, positions, corners, faces
    else:
        octree = low.modifiers.new("octree_cage", "REMESH")
        octree.mode = "SMOOTH"
        octree.octree_depth = 7
        octree.scale = 0.9
        octree.threshold = 0.1
        octree.use_remove_disconnected = True
        octree.use_smooth_shade = False
        bpy.ops.object.modifier_apply(modifier=octree.name)

        bm = bmesh.new()
        bm.from_mesh(low.data)
        for _ in range(8):
            bm.edges.ensure_lookup_table()
            bad_edges = [e for e in bm.edges if len(e.link_faces) > 2]
            if not bad_edges:
                break
            bad_faces = set()
            for edge in bad_edges:
                bad_faces.update(edge.link_faces)
            bmesh.ops.delete(bm, geom=list(bad_faces), context="FACES")
            bm.edges.ensure_lookup_table()
            boundary = [e for e in bm.edges if e.is_boundary]
            if boundary:
                bmesh.ops.holes_fill(bm, edges=boundary, sides=4)
            bmesh.ops.recalc_face_normals(bm, faces=bm.faces)
        bm.to_mesh(low.data)
        bm.free()
        low.data.update()

    # Open garments, leaves and thin shells disappear in a signed volume.
    # Give the working surface a small thickness before rebuilding the cage.
    resolution = min(256, max(96, round(140 * math.sqrt(args.target_faces / 24000))))
    if args.detail:
        shell = low.modifiers.new("protect_sheets", "SOLIDIFY")
        shell.thickness = 1.65 * max_dim / resolution
        shell.offset = 0
        shell.use_rim = True
        bpy.ops.object.modifier_apply(modifier=shell.name)
    voxel = low.modifiers.new("manifold_voxel", "REMESH")
    voxel.mode = "VOXEL"
    voxel.voxel_size = max_dim / (resolution if args.detail else 200.0)
    voxel.adaptivity = 0.0
    bpy.ops.object.modifier_apply(modifier=voxel.name)

    bm = bmesh.new()
    bm.from_mesh(low.data)
    seen = set()
    comps = []
    for f in bm.faces:
        if f in seen:
            continue
        stack = [f]
        seen.add(f)
        fs = []
        while stack:
            cur = stack.pop()
            fs.append(cur)
            for edge in cur.edges:
                for nf in edge.link_faces:
                    if nf not in seen:
                        seen.add(nf)
                        stack.append(nf)
        comps.append(fs)
    comps.sort(key=len, reverse=True)
    if not comps:
        raise RuntimeError("voxel cage has no faces")
    # Keep small disconnected accessories in the detailed version. Only
    # discard specks too small for the requested retopology budget.
    cutoff = 8 if args.detail else len(comps[0])
    discarded = [c for c in comps[1:] if not args.detail or len(c) < cutoff]
    if discarded:
        bmesh.ops.delete(bm, geom=[f for c in discarded for f in c], context="FACES")
    loose = [v for v in bm.verts if not v.link_faces]
    if loose:
        bmesh.ops.delete(bm, geom=loose, context="VERTS")
    bmesh.ops.recalc_face_normals(bm, faces=bm.faces)
    bm.edges.ensure_lookup_table()
    min_edge = min((e.verts[0].co - e.verts[1].co).length for e in bm.edges)
    bm.to_mesh(low.data)
    bm.free()
    low.data.update()

    # Keep a copy of the watertight cage as the normal-map bake source. The
    # raw Pixal3D high-poly surface is noisy/self-folded, so geometric normal
    # transfer from it produces chaotic tangent normals; the cleaned cage is
    # the smooth-shaded surface the smart mesh is actually retopologized from.
    normal_source = low.copy()
    normal_source.data = low.data.copy()
    normal_source.name = "SmartNormalSource"
    bpy.context.scene.collection.objects.link(normal_source)
    bm = bmesh.new()
    bm.from_mesh(normal_source.data)
    bmesh.ops.recalc_face_normals(bm, faces=bm.faces)
    if bm.calc_volume(signed=True) < 0:
        bmesh.ops.reverse_faces(bm, faces=bm.faces)
    bm.to_mesh(normal_source.data)
    bm.free()
    normal_source.data.update()
    mat_cage = bpy.data.materials.new("SmartNormalSourceMat")
    mat_cage.use_nodes = True
    normal_source.data.materials.clear()
    normal_source.data.materials.append(mat_cage)
    bpy.ops.object.select_all(action="DESELECT")
    normal_source.select_set(True)
    bpy.context.view_layer.objects.active = normal_source
    bpy.ops.object.shade_smooth()
    bpy.ops.object.select_all(action="DESELECT")
    low.select_set(True)
    bpy.context.view_layer.objects.active = low

    if args.detail:
        t1 = time.time()
        print(f"smart_mesh: detailed voxel cage {len(low.data.polygons)}", flush=True)
    else:
        # QuadriFlow rejects edges shorter than 1e-4 (absolute units). Scale the
        # working cage up during remeshing, then scale it back for baking.
        scale_factor = max(1.0, 5e-4 / max(min_edge, 1e-12))
        scale_factor = min(scale_factor, 1e6)
        low.scale = (scale_factor,) * 3
        bpy.ops.object.transform_apply(location=False, rotation=False, scale=True)
        bpy.context.view_layer.update()

        t1 = time.time()
        print(f"smart_mesh: cage faces={len(low.data.polygons)} scale={scale_factor:.0f}; quadriflow start target={args.target_faces}", flush=True)
        bpy.ops.object.quadriflow_remesh(
            mode="FACES",
            target_faces=int(args.target_faces),
            use_mesh_symmetry=not args.detail,
            use_preserve_sharp=True,
            use_preserve_boundary=False,
            smooth_normals=False,
            seed=0,
        )
        low.scale = (1.0 / scale_factor,) * 3
        bpy.ops.object.transform_apply(location=False, rotation=False, scale=True)
    # Make sure the retopologized mesh faces and shades outward consistently.
    bm = bmesh.new()
    bm.from_mesh(low.data)
    bmesh.ops.recalc_face_normals(bm, faces=bm.faces)
    if bm.calc_volume(signed=True) < 0:
        bmesh.ops.reverse_faces(bm, faces=bm.faces)
    bm.to_mesh(low.data)
    bm.free()
    low.data.update()
    bpy.ops.object.select_all(action="DESELECT")
    low.select_set(True)
    bpy.context.view_layer.objects.active = low
    bpy.ops.object.shade_smooth()
    t2 = time.time()
    low_faces = len(low.data.polygons)
    if not 0 < low_faces <= (4 if args.detail else 2) * args.target_faces:
        raise RuntimeError("Empty or oversized cage")
    tri_faces = sum(1 for p in low.data.polygons if len(p.vertices) == 3)
    quad_faces = sum(1 for p in low.data.polygons if len(p.vertices) == 4)
    check = bmesh.new()
    check.from_mesh(low.data)
    boundary_count = sum(edge.is_boundary for edge in check.edges)
    nonmanifold_count = sum(len(edge.link_faces) > 2 for edge in check.edges)
    check.free()
    if args.detail and (boundary_count or nonmanifold_count):
        raise RuntimeError(f"invalid detail cage: {boundary_count} boundary, {nonmanifold_count} nonmanifold")
    print(f"smart_mesh: topology done faces={low_faces} tris={tri_faces} in {t2-t1:.1f}s", flush=True)

    # Fresh UV atlas for the retopologized mesh.
    while low.data.uv_layers:
        low.data.uv_layers.remove(low.data.uv_layers[0])
    bpy.ops.object.mode_set(mode="EDIT")
    bpy.ops.mesh.select_all(action="SELECT")
    bpy.ops.uv.smart_project(angle_limit=math.radians(66.0), island_margin=0.02,
                             area_weight=0.0, correct_aspect=True, scale_to_bounds=False)
    bpy.ops.uv.pack_islands(margin=0.01)
    bpy.ops.object.mode_set(mode="OBJECT")
    t3 = time.time()
    print(f"smart_mesh: uv done {len(low.data.uv_layers)} layer in {t3-t2:.1f}s", flush=True)

    # Bake targets.
    size = int(args.texture_size)
    img_base = bpy.data.images.new("SmartBaseColor", width=size, height=size, alpha=False)
    img_base.colorspace_settings.name = "sRGB"
    img_orm = bpy.data.images.new("SmartORM", width=size, height=size, alpha=False)
    img_orm.colorspace_settings.name = "Non-Color"
    img_normal = bpy.data.images.new("SmartNormal", width=size, height=size, alpha=False)
    img_normal.colorspace_settings.name = "Non-Color"

    # Minimal bake-target material on the low mesh. The final PBR material is
    # rebuilt after baking so the low shader's normal map (blank during the
    # bake) cannot disturb the selected-to-active normal pass.
    mat_bake = bpy.data.materials.new("SmartBakeTarget")
    mat_bake.use_nodes = True
    mat_bake.node_tree.nodes.clear()
    bake_node = mat_bake.node_tree.nodes.new("ShaderNodeTexImage")
    mat_bake.node_tree.nodes.active = bake_node
    low.data.materials.clear()
    low.data.materials.append(mat_bake)

    scene = bpy.context.scene
    scene.render.engine = "CYCLES"
    scene.cycles.samples = 1
    scene.cycles.use_denoising = False
    # selected->active: high is source, low is active target
    bpy.ops.object.select_all(action="DESELECT")
    high.select_set(True)
    low.select_set(True)
    bpy.context.view_layer.objects.active = low

    def set_active_image(image):
        for n in mat_bake.node_tree.nodes:
            n.select = False
        bake_node.image = image
        bake_node.select = True
        mat_bake.node_tree.nodes.active = bake_node

    def save_image(image, name):
        path = tmpdir / f"{name}.png"
        image.filepath_raw = str(path)
        image.file_format = "PNG"
        image.save()
        return path

    # Temporary emission source material on high for texture transfer.
    def make_emit_source(src_image, tag):
        mat = bpy.data.materials.new(f"SmartBakeSrc_{tag}")
        mat.use_nodes = True
        nt = mat.node_tree
        nt.nodes.clear()
        tex = nt.nodes.new("ShaderNodeTexImage")
        tex.image = src_image
        tex.image.colorspace_settings.name = "sRGB" if tag == "base" else "Non-Color"
        emit = nt.nodes.new("ShaderNodeEmission")
        outn = nt.nodes.new("ShaderNodeOutputMaterial")
        nt.links.new(tex.outputs["Color"], emit.inputs["Color"])
        nt.links.new(emit.outputs["Emission"], outn.inputs["Surface"])
        high.data.materials.clear()
        high.data.materials.append(mat)
        return mat

    orig_mats = list(high.data.materials)

    def bake_selected_to_active(image, bake_type, pass_filter=None, margin=8):
        set_active_image(image)
        kwargs = dict(type=bake_type, margin=margin, use_selected_to_active=True,
                      cage_extrusion=max_dim * 0.005 if args.detail else 0.0,
                      max_ray_distance=max_dim * 0.035 if args.detail else 0.0, use_clear=True)
        if pass_filter is not None:
            kwargs["pass_filter"] = pass_filter
        bpy.ops.object.bake(**kwargs)

    # Base colour via emission of the source texture.
    if base_src is not None:
        make_emit_source(base_src, "base")
        bake_selected_to_active(img_base, "EMIT")
        save_image(img_base, "smart_base")
    # ORM (R=AO, G=Roughness, B=Metallic) via emission of packed source.
    if orm_src is not None:
        make_emit_source(orm_src, "orm")
        bake_selected_to_active(img_orm, "EMIT")
        save_image(img_orm, "smart_orm")
    # Normal: restore source material and bake selected-to-active normals.
    high.data.materials.clear()
    for m in orig_mats:
        high.data.materials.append(m)
    if normal_src is not None:
        set_active_image(img_normal)
        bpy.ops.object.select_all(action="DESELECT")
        normal_source.select_set(True)
        low.select_set(True)
        bpy.context.view_layer.objects.active = low
        bpy.ops.object.bake(type="NORMAL", normal_space="TANGENT", margin=8,
                            use_selected_to_active=True,
                            cage_extrusion=max_dim * 0.02,
                            max_ray_distance=max_dim * 0.05, use_clear=True)
        save_image(img_normal, "smart_normal")
    t4 = time.time()
    print(f"smart_mesh: bake done in {t4-t3:.1f}s", flush=True)

    # Build the final PBR material using the baked maps (copying the source
    # material preserves its glTF occlusion-group wiring).
    mat_final = src_mat.copy() if src_mat else bpy.data.materials.new("SmartMaterial")
    if not mat_final.use_nodes:
        mat_final.use_nodes = True
    replaced = {"base": 0, "orm": 0, "normal": 0}
    for node in mat_final.node_tree.nodes:
        if node.type != "TEX_IMAGE" or node.image is None:
            continue
        if base_src is not None and node.image == base_src:
            node.image = img_base
            replaced["base"] += 1
        if normal_src is not None and node.image == normal_src:
            node.image = img_normal
            replaced["normal"] += 1
        if orm_src is not None and node.image == orm_src:
            node.image = img_orm
            replaced["orm"] += 1
    low.data.materials.clear()
    low.data.materials.append(mat_final)
    print("smart_mesh: final material textures replaced", replaced, flush=True)

    # Keep only the smart mesh and export a self-contained GLB.
    bpy.ops.object.select_all(action="DESELECT")
    low.select_set(True)
    bpy.context.view_layer.objects.active = low
    bpy.ops.export_scene.gltf(
        filepath=str(out), export_format="GLB", use_selection=True,
        export_apply=True, export_animations=False, export_cameras=False,
        export_lights=False, export_yup=True,
    )
    t5 = time.time()
    report = {
        "inputFaces": src_faces,
        "faces": low_faces,
        "triangles": tri_faces,
        "quads": quad_faces,
        "detail": args.detail,
        "topology": "voxel" if args.detail else "quadriflow",
        "cageComponentsKept": len(comps) - len(discarded),
        "boundaryEdges": boundary_count,
        "nonManifoldEdges": nonmanifold_count,
        "textureSize": size,
        "bytes": out.stat().st_size,
        "quadriflowSeconds": 0 if args.detail else round(t2 - t1, 1),
        "uvSeconds": round(t3 - t2, 1),
        "bakeSeconds": round(t4 - t3, 1),
        "totalSeconds": round(t5 - t0, 1),
    }
    print("SMART_RESULT " + json.dumps(report, ensure_ascii=False), flush=True)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
