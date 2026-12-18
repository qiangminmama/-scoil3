"""Run the official ComfyUI "Pixal3D & TRELLIS.2: Image to Model" template on a
headless host.

ComfyUI's /prompt endpoint only accepts API-format graphs, while the shipped
templates are UI-format (``nodes`` + ``links``). This script converts the UI
graph to API form using the server's own ``/object_info`` schema, so widget
values land on the right socket names without hand-maintaining a mapping.

Usage (on the GPU host):
    python run_pixal3d.py --image /path/to/photo.jpg --out /path/to/out_dir \
        [--prompt-name 3d/ComfyUI] [--texture 4096] [--seed 42]

Prints progress lines and, on success, the path of the exported .glb.
"""
from __future__ import annotations

import argparse
import json
import mimetypes
import os
import shutil
import sys
import time
import urllib.error
import urllib.parse
import urllib.request
import uuid
from pathlib import Path

HOST = "http://127.0.0.1:8188"
# Kinds the frontend renders as a value widget. Anything else (MODEL, IMAGE,
# MASK, MESH, VAE, FILE_3D*, LOAD3D_*, ...) is a link-only port.
WIDGET_KINDS = {"INT", "FLOAT", "STRING", "BOOLEAN", "COMBO", "COLOR", "LOAD_3D"}
WIDGET_PREFIXES = ("COMFY_",)  # e.g. COMFY_DYNAMICCOMBO_V3
SKIP_TYPES = {"Note", "MarkdownNote", "Reroute", "PrimitiveNode"}
# Nodes the browser serialises with custom widget types that /object_info does
# not expose as INT/FLOAT/STRING/BOOLEAN/COMBO, so the generic mapper shifts.
WIDGET_OVERRIDES = {
    "Save3DAdvanced": ["filename_prefix", "viewport_state", "width", "height"],
}
# Note: PreviewImage in this ComfyUI build is a pass-through (IMAGE in, IMAGE
# out) that the template wires between the bake nodes and ApplyTextureToMesh,
# so preview nodes must NOT be pruned.


def http_get(path: str, timeout: float = 60.0):
    with urllib.request.urlopen(HOST + path, timeout=timeout) as r:
        return json.loads(r.read())


def http_post_json(path: str, payload, timeout: float = 60.0):
    data = json.dumps(payload).encode()
    req = urllib.request.Request(HOST + path, data=data,
                                 headers={"Content-Type": "application/json"})
    with urllib.request.urlopen(req, timeout=timeout) as r:
        return json.loads(r.read())


def http_post_file(path: str, field: str, filename: str, blob: bytes, timeout: float = 300.0):
    boundary = "----pixal3d" + uuid.uuid4().hex
    ctype = mimetypes.guess_type(filename)[0] or "application/octet-stream"
    body = b"".join([
        f"--{boundary}\r\n".encode(),
        f'Content-Disposition: form-data; name="{field}"; filename="{filename}"\r\n'.encode(),
        f"Content-Type: {ctype}\r\n\r\n".encode(),
        blob, b"\r\n",
        f"--{boundary}--\r\n".encode(),
    ])
    req = urllib.request.Request(
        HOST + path, data=body,
        headers={"Content-Type": f"multipart/form-data; boundary={boundary}"})
    with urllib.request.urlopen(req, timeout=timeout) as r:
        return json.loads(r.read())


# --------------------------------------------------------------------------- #
# schema helpers
# --------------------------------------------------------------------------- #
def widget_specs(spec: dict) -> list[tuple[str, str, dict]]:
    """Ordered (name, kind, options) of every socket the frontend renders as a widget."""
    out: list[tuple[str, str, dict]] = []
    inputs = spec.get("input") or {}
    for section in ("required", "optional"):
        for name, raw in (inputs.get(section) or {}).items():
            kind = raw[0] if isinstance(raw, (list, tuple)) else raw
            opts = raw[1] if isinstance(raw, (list, tuple)) and len(raw) > 1 and isinstance(raw[1], dict) else {}
            if opts.get("forceInput"):
                continue  # rendered as a link-only port
            if isinstance(kind, list):
                kind = "COMBO"
            if kind not in WIDGET_KINDS and not str(kind).startswith(WIDGET_PREFIXES):
                continue
            out.append((name, kind, opts))
    return out


CONTROL_VALUES = {"fixed", "increment", "decrement", "randomize"}


def map_widgets(spec: dict, values: list, cls: str = "") -> dict:
    """Serialised widget values -> flat {socket name: value}.

    Layout wrinkles:
      * a dynamic combo (``COMFY_DYNAMICCOMBO_V3``) serialises as the selected
        option key followed by that option's own sub-widgets (e.g. RemeshMesh
        ``solid`` -> fill, qef);
      * a seed INT carries a trailing ``fixed/increment/...`` combo.
    Both are walked explicitly here, so the template's own values survive.
    """
    if cls in WIDGET_OVERRIDES:
        names = WIDGET_OVERRIDES[cls]
        if len(values) >= len(names):
            return {n: v for n, v in zip(names, values)}
    specs = widget_specs(spec)
    if not values:
        return {}
    if len(values) == len(specs) and not any(str(k).startswith(WIDGET_PREFIXES) for _n, k, _o in specs):
        return {name: v for (name, _k, _o), v in zip(specs, values)}

    out: dict = {}
    i = 0
    for name, kind, opts in specs:
        if i >= len(values):
            break
        if str(kind).startswith(WIDGET_PREFIXES):
            key = values[i]
            i += 1
            out[name] = key
            option = next((o for o in (opts.get("options") or []) if o.get("key") == key), None)
            if option:
                # sub-widgets of the selected option are namespaced: "sign_mode.fill"
                sub_spec = option.get("inputs") or {}
                for sub_name, _sk, _so in widget_specs({"input": sub_spec}):
                    if i >= len(values):
                        break
                    out[f"{name}.{sub_name}"] = values[i]
                    i += 1
            continue
        out[name] = values[i]
        i += 1
        if i < len(values) and isinstance(values[i], str) and values[i] in CONTROL_VALUES:
            i += 1
    return out


def resolve_switches(api: dict) -> list[str]:
    """Collapse ``ComfySwitchNode``s whose condition is a literal.

    ComfyUI validates *every* node in a prompt before running anything, and
    laziness only applies to execution, so an unused branch (here: the
    TRELLIS.2 UNet that Comfy-Org never published) fails validation and the
    whole prompt is rejected. Rewiring the selected branch in and deleting the
    switch lets the ancestry prune throw the dead branch away.
    """
    removed: list[str] = []
    while True:
        target = None
        for nid, node in api.items():
            if node["class_type"] != "ComfySwitchNode":
                continue
            cond = node["inputs"].get("switch")
            value = None
            if isinstance(cond, bool):
                value = cond
            elif isinstance(cond, list) and len(cond) == 2:
                src = api.get(cond[0])
                if src and src["class_type"] == "PrimitiveBoolean":
                    value = bool(src["inputs"].get("value", False))
            if value is None:
                continue
            selected = node["inputs"].get("on_true" if value else "on_false")
            if not isinstance(selected, list) or len(selected) != 2:
                continue
            target = (nid, list(selected))
            break
        if target is None:
            break
        nid, selected = target
        for other in api.values():
            for key, val in other["inputs"].items():
                if isinstance(val, list) and len(val) == 2 and val[0] == nid:
                    other["inputs"][key] = list(selected)
        removed.append(f"{nid}:ComfySwitchNode->{selected[0]}")
        del api[nid]
    return removed


def fill_defaults(api: dict, object_info: dict) -> None:
    """ComfyUI validates that every required socket is present in the prompt, so
    supply schema defaults for value widgets the template did not serialise."""
    for node in api.values():
        spec = object_info.get(node["class_type"]) or {}
        for section in ("required",):
            for name, raw in ((spec.get("input") or {}).get(section) or {}).items():
                if name in node["inputs"]:
                    continue
                kind = raw[0] if isinstance(raw, (list, tuple)) else raw
                opts = raw[1] if isinstance(raw, (list, tuple)) and len(raw) > 1 and isinstance(raw[1], dict) else {}
                if opts.get("forceInput"):
                    continue
                if isinstance(kind, list):
                    kind = "COMBO"
                if kind not in WIDGET_KINDS and not str(kind).startswith(WIDGET_PREFIXES):
                    continue
                if "default" in opts and opts["default"] is not None:
                    node["inputs"][name] = opts["default"]
        # dynamic combos: fill the sub-widget defaults of the *selected* option
        for name, raw in ((spec.get("input") or {}).get("required") or {}).items():
            kind = raw[0] if isinstance(raw, (list, tuple)) else raw
            if not str(kind).startswith(WIDGET_PREFIXES):
                continue
            opts = raw[1] if isinstance(raw, (list, tuple)) and len(raw) > 1 and isinstance(raw[1], dict) else {}
            key = node["inputs"].get(name)
            option = next((o for o in (opts.get("options") or []) if o.get("key") == key), None)
            if not option:
                continue
            for sub_name, _sk, sub_opts in widget_specs({"input": option.get("inputs") or {}}):
                full = f"{name}.{sub_name}"
                if full not in node["inputs"] and "default" in sub_opts and sub_opts["default"] is not None:
                    node["inputs"][full] = sub_opts["default"]


# --------------------------------------------------------------------------- #
# conversion
# --------------------------------------------------------------------------- #
def ui_to_api(workflow: dict, object_info: dict) -> tuple[dict, list[str]]:
    nodes = {n["id"]: n for n in workflow["nodes"]}
    links = {l[0]: l for l in workflow.get("links", [])}

    # dst node id -> {input name: [src id str, src slot]}
    incoming: dict[int, dict[str, list]] = {}
    for lid, node in nodes.items():
        for slot, inp in enumerate(node.get("inputs") or []):
            if inp.get("link") is None:
                continue
            l = links.get(inp["link"])
            if l is None:
                continue
            incoming.setdefault(lid, {})[inp["name"]] = [str(l[1]), l[2]]

    api: dict[str, dict] = {}
    dropped: list[str] = []
    for nid, node in nodes.items():
        ntype = node["type"]
        if ntype in SKIP_TYPES:
            dropped.append(f"{nid}:{ntype}")
            continue
        spec = object_info.get(ntype)
        if spec is None:
            dropped.append(f"{nid}:{ntype}(no schema)")
            continue
        linked = incoming.get(nid, {})
        widgets = map_widgets(spec, node.get("widgets_values") or [], ntype) \
            if isinstance(node.get("widgets_values"), list) else dict(node.get("widgets_values") or {})
        inputs = dict(widgets)
        for name, src in linked.items():
            inputs[name] = src
        api[str(nid)] = {"class_type": ntype, "inputs": inputs,
                         "_meta": {"title": node.get("title") or ntype}}
    return api, dropped


# --------------------------------------------------------------------------- #
# main
# --------------------------------------------------------------------------- #
def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--image", required=True)
    ap.add_argument("--out", required=True)
    ap.add_argument("--template", required=True)
    ap.add_argument("--prompt-name", default="3d/ComfyUI")
    ap.add_argument("--texture", type=int, default=0,
                    help="override the Texture Resolution PrimitiveInt (0 = template default)")
    ap.add_argument("--resolution", type=int, default=0,
                    help="override Trellis2UpsampleStage target_resolution (0 = template default 1536)")
    ap.add_argument("--seed", type=int, default=0, help="override KSampler seeds (0 = keep)")
    ap.add_argument("--faces", type=int, default=0,
                    help="override DecimateMesh target_face_count (0 = template default 700000)")
    ap.add_argument("--sign-mode", default="", choices=["", "solid", "sdf", "udf"],
                    help="override RemeshMesh sign_mode (template: solid)")
    ap.add_argument("--dump-api", help="write the converted API prompt here and exit")
    ap.add_argument("--timeout", type=float, default=7200)
    args = ap.parse_args()

    workflow = json.loads(Path(args.template).read_text())
    object_info = http_get("/object_info")
    print(f"object_info: {len(object_info)} node types", flush=True)

    api, dropped = ui_to_api(workflow, object_info)
    print(f"converted nodes: {len(api)}  skipped: {dropped}", flush=True)

    # prune everything the GLB export does not depend on
    collapsed = resolve_switches(api)
    print(f"collapsed switches: {collapsed}", flush=True)
    roots = [k for k, v in api.items() if v["class_type"] == "Save3DAdvanced"]
    if not roots:
        raise SystemExit("template has no Save3DAdvanced node")
    # keep only the subgraph feeding the GLB export nodes
    keep: set[str] = set()
    for root in roots:
        stack = [root]
        while stack:
            cur = stack.pop()
            if cur in keep or cur not in api:
                continue
            keep.add(cur)
            for v in api[cur]["inputs"].values():
                if isinstance(v, list) and len(v) == 2 and isinstance(v[0], str):
                    stack.append(v[0])
    removed = []
    for k in [k for k in api if k not in keep]:
        removed.append(f"{k}:{api[k]['class_type']}")
        del api[k]
    print(f"pruned {len(removed)} dead nodes: {removed}", flush=True)

    # upload the input image and retarget LoadImage
    img_bytes = Path(args.image).read_bytes()
    up = http_post_file("/upload/image", "image", Path(args.image).name, img_bytes)
    remote_name = up.get("name") or Path(args.image).name
    if up.get("subfolder"):
        remote_name = f"{up['subfolder']}/{remote_name}"
    print(f"uploaded image as {remote_name}", flush=True)
    for node in api.values():
        if node["class_type"] == "LoadImage":
            node["inputs"]["image"] = remote_name
            node["inputs"].pop("upload", None)

    for node in api.values():
        if args.seed and node["class_type"] == "KSampler":
            node["inputs"]["seed"] = args.seed
        if args.texture and node["class_type"] == "PrimitiveInt":
            node["inputs"]["value"] = args.texture
        if args.resolution and node["class_type"] == "Trellis2UpsampleStage":
            node["inputs"]["target_resolution"] = args.resolution
        if args.faces and node["class_type"] == "DecimateMesh":
            node["inputs"]["target_face_count"] = args.faces
        if args.sign_mode and node["class_type"] == "RemeshMesh":
            node["inputs"]["sign_mode"] = args.sign_mode
            for key in [k for k in list(node["inputs"]) if k.startswith("sign_mode.")]:
                del node["inputs"][key]
        if node["class_type"] == "Save3DAdvanced":
            node["inputs"]["filename_prefix"] = args.prompt_name

    # after the overrides: a changed dynamic combo needs its new sub-widget defaults
    fill_defaults(api, object_info)

    if args.dump_api:
        Path(args.dump_api).write_text(json.dumps(api, indent=1))
        print(f"wrote {args.dump_api}")
        return

    prompt_id = uuid.uuid4().hex
    try:
        res = http_post_json("/prompt", {"prompt": api, "client_id": prompt_id})
    except urllib.error.HTTPError as e:
        body = e.read().decode("utf-8", "replace")
        print(f"PROMPT REJECTED HTTP {e.code}:", body[:6000], flush=True)
        raise SystemExit(2)
    if "error" in res:
        print("PROMPT REJECTED:", json.dumps(res, indent=1)[:4000])
        raise SystemExit(2)
    if res.get("node_errors"):
        print("NODE ERRORS:", json.dumps(res["node_errors"], indent=1)[:4000], flush=True)
    pid = res.get("prompt_id")
    print(f"queued prompt {pid}", flush=True)

    t0 = time.time()
    last = ""
    while time.time() - t0 < args.timeout:
        hist = http_get(f"/history/{pid}")
        if pid in hist:
            entry = hist[pid]
            status = entry.get("status") or {}
            if status.get("status_str") == "error":
                print("RUN FAILED:", json.dumps(status, indent=1)[:4000])
                raise SystemExit(3)
            if status.get("completed"):
                outs = entry.get("outputs") or {}
                glbs = []
                for node_out in outs.values():
                    for v in node_out.values():
                        if isinstance(v, list):
                            for item in v:
                                if isinstance(item, dict) and str(item.get("filename", "")).lower().endswith(
                                        (".glb", ".gltf")):
                                    glbs.append(item)
                print(f"completed in {time.time() - t0:.1f}s; files={glbs}", flush=True)
                if not glbs:
                    print(json.dumps(outs, indent=1)[:2000])
                    raise SystemExit(4)
                os.makedirs(args.out, exist_ok=True)
                for g in glbs:
                    src = Path("/opt/wm-data/comfy/output") / g.get("subfolder", "") / g["filename"]
                    dst = Path(args.out) / Path(g["filename"]).name
                    shutil.copyfile(src, dst)
                    print(f"GLB {dst} ({dst.stat().st_size / 1e6:.1f} MB)", flush=True)
                print("PIXAL3D_DONE")
                return
        prog = http_get("/prompt")
        q = len(prog.get("queue_running") or []), len(prog.get("queue_pending") or [])
        msg = f"[{int(time.time() - t0):4d}s] running={q[0]} pending={q[1]}"
        if msg != last:
            print(msg, flush=True)
            last = msg
        time.sleep(5)
    raise SystemExit("timeout waiting for ComfyUI")


if __name__ == "__main__":
    main()
