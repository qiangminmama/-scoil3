# Pixal3D + ComfyUI on host A

Single image → textured PBR `.glb`, using Tencent ARC's **Pixal3D**
(SIGGRAPH 2026) as shipped inside ComfyUI core. No custom nodes, no CUDA
compilation: the sparse-conv / voxel / mesh kernels arrive prebuilt in the
`comfy-kitchen` wheel.

## What is installed

| Piece | Version / path |
|---|---|
| ComfyUI | `master` at `/opt/wm-data/comfy/ComfyUI` |
| venv | `/opt/wm-data/comfy/venv` (python 3.10, **separate from the SEVA venv**) |
| torch | 2.14.1+cu130 |
| Pixal3D UNet | `models/diffusion_models/pixal3d_int8_convrot.safetensors` (5.3 GiB) |
| Shape VAE | `models/vae/trellis_2_shape_vae_bf16.safetensors` |
| Texture VAE | `models/vae/trellis_2_texture_vae_bf16.safetensors` |
| DINOv3 + NAF | `models/clip_vision/dino_v3_L_naf_fp32.safetensors` |
| MoGe-2 (FOV) | `models/geometry_estimation/moge_2_vitl_normal_fp16.safetensors` |
| BiRefNet (cutout) | `models/background_removal/birefnet.safetensors` |
| weights source | `https://hf-mirror.com/Comfy-Org/{Pixal3D,MoGe,BiRefNet}` |

Everything lives on the data volume `/opt/wm-data`; the 48 GB root disk only
has ~2 GB free and is not used.

## Host quirks (why the scripts look like this)

* `huggingface.co` and `raw.githubusercontent.com` are unreachable → weights
  come from `hf-mirror.com` (`HF_ENDPOINT`), code from `github.com`.
* The default PyPI CDN serves this host at ~30 KB/s, which makes a 554 MB
  torch wheel a 5-hour download. All pip installs use the Tsinghua mirror
  (`-i https://pypi.tuna.tsinghua.edu.cn/simple`, ~40 MB/s).
* `comfyui-workflow-templates` is installable from the Tencent mirror
  (`0.11.134`, verified); it only feeds the in-UI template gallery and is not
  needed by the API runner, which reads the workflow JSON directly.
* hf-mirror throttles a **single** connection to 200–400 KB/s, so the ten
  gigabytes of weights took hours sequentially. `data/dl_pixal3d_parallel.py`
  (on the host as `/opt/wm-data/comfy/dl_parallel.py`) splits each file into
  64 MiB ranges over 8 connections and reaches 27–38 MiB/s; all six files
  landed in about four minutes.

## What the template actually needs

The shipped graph is `3d_pixal3d_trellis2_image_to_model.json` (66 nodes,
UI format, no subgraph definitions). It carries **two** pipelines behind a
`PrimitiveBoolean` (node 316, "Switch to Trellis2"), default `false`:

* `false` → Pixal3D: `UNETLoader(pixal3d_int8_convrot)` → shape/upsample/
  texture stages → bake → `ApplyTextureToMesh` → `Save3DAdvanced`.
* `true`  → TRELLIS.2 base model `trellis_2_int8_convrot.safetensors`, which
  is **not** published in `Comfy-Org/Pixal3D` (only `pixal3d_bf16`,
  `pixal3d_int8_convrot`, `pixal3d_multiview_bf16`,
  `pixal3d_multiview_int8_convrot` exist). It is not downloaded.

`ComfySwitchNode` implements `check_lazy_status`, so with the flag `false`
the TRELLIS.2 branch is never evaluated and its missing UNet is harmless —
but only when the branch sits behind a switch.

Two conversion gotchas found the hard way:

* `Save3DAdvanced`'s `viewport_state` is a custom widget type that
  `/object_info` does not report as INT/FLOAT/STRING/COMBO, so a naive
  widget-order mapping shifts `width`/`height` by one slot. The runner pins
  the order explicitly.
* `PreviewImage` in this build is a **pass-through** (`IMAGE` in, `IMAGE`
  out, `output_node=True`) and the template routes the bake results
  (`base_color` / `metallic` / `roughness` / AO / normal) *through* it into
  `ApplyTextureToMesh`. Pruning preview nodes as "dead sinks" breaks the
  graph: validation then fails with `ApplyTextureToMesh … '207'`.

The general rule the runner now implements for widget order:

1. Treat `INT / FLOAT / STRING / BOOLEAN / COMBO / COLOR / LOAD_3D` and any
   `COMFY_*` kind (`COMFY_DYNAMICCOMBO_V3`) as value widgets; everything else
   (`MODEL`, `IMAGE`, `MASK`, `MESH`, `VAE`, `FILE_3D*`, …) is link-only.
2. Walk the serialised list in socket order, absorbing the trailing
   `fixed/increment/...` combo that follows a seed.
3. If a node has a dynamic combo **and** the list is longer than the schema,
   the slot layout is unknowable (a dynamic combo flattens to N slots) — drop
   that node's widgets and let the server apply schema defaults. This hits
   `RemeshMesh` (voxel remesh at 512 instead of the template's 768, a
   negligible difference), not the samplers.

`ImageCropToMask.background` is a `COLOR` widget (`#000000`); missing it fails
validation with `ImageCropToMask 312: Required input is missing: background`
and silently drops the whole mesh branch, leaving only the preview nodes to
"complete".

## Start / stop

```bash
systemctl status comfyui        # or: bash /opt/wm-data/comfy/start_comfy.sh
```

Reach the UI from the workstation:

```powershell
# netbridge first (physical NIC bypass for the sing-box TUN)
python tools\netbridge.py 2223 ip.fz8.suanlix.cn 17348 192.168.1.2
# then a local port-forward for 8188
```

## Run the pipeline headlessly

ComfyUI's `/prompt` endpoint only accepts API-format graphs while the shipped
templates are UI-format. `tools/pixal3d/run_pixal3d.py` (on the host as
`/opt/wm-data/comfy/run_pixal3d.py`) converts a template using the server's
own `/object_info`, keeps only the subgraph feeding `Save3DAdvanced`, uploads
the image and waits for the `.glb`. On the host the wrapper is
`/opt/wm-data/comfy/run_pixal3d.sh`:

```bash
/opt/wm-data/comfy/run_pixal3d.sh input/subject.png out 2048 42 1024
#                            image           outdir  tex  seed resolution
```

or directly:

```bash
/opt/wm-data/comfy/venv/bin/python run_pixal3d.py \
  --template /tmp/pixal3d_wf.json \
  --image /opt/wm-data/comfy/input/subject.png \
  --out /opt/wm-data/comfy/out \
  --texture 2048 --seed 42 --resolution 1024
```

* `--texture` overrides the "Texture Resolution" `PrimitiveInt` (template
  default 4096 → 16.7 M texels; 2048 is the sane choice for 10 GB).
* `--resolution` overrides `Trellis2UpsampleStage.target_resolution`
  (template default **1536**, the upstream paper setting; 1024 for this card).
* `--dump-api out.json` writes the converted prompt without queueing it.

## VRAM reality on the 10 GB 3080

The template defaults are sized for a 24 GB card: shape upsample to 1536 and a
4096 texture bake. On a 3080 run 1024 / 2048. Also:

* one job at a time, never two;
* ComfyUI 0.48 starts with `DynamicVRAM` + `comfy-aimdo` (async weight
  offloading with 2 streams, 31 GB pinned-memory budget), which is what makes
  the int8 UNet fit at all — keep `--lowvram` off unless the run actually
  OOMs, it only slows things down;
* ComfyUI holds intermediates in RAM, so leave ~12 GB free (the box has 47 GB).

## Results

`.glb` files land in `ComfyUI/output/3d/…`; the runner also copies them to
`--out`.

## 网站接入（/generate 单图生成）

`/pixal.html` 已下线为跳转页，单图生成并入站点原有的「参考图生成」页（`/generate`）。
前端 `frontend/src/pages/GenerateModel.tsx` 上传照片 + 质量档位，提交
`POST /api/pixal-jobs`（multipart：`file`、`quality=fast|standard|high`）。
`/api/seva-jobs` 保留为同一实现的别名，供旧的 MultiView 页兼容。

处理链路：

1. `app/main.py` 校验图片（每边 ≥256px、≤25 MiB；超过 24MP 自动等比缩小，
   不拒绝），支持 JPG/PNG/WebP/HEIC（HEIC 由 `pillow-heif` 解码），按内容
   哈希存 `inputs/<sha256>.png`，入队 `pixal-v1:<digest>:<quality>`。
2. `app/runner.py` 的 `pixal-v1` 分支把 `worker/pixal_job.py`、
   `worker/pixal3d_api.json`、`worker/build_lods.py`、`worker/inspect_asset.py`
   和输入图上传到 GPU 主机工作区，用 `flock` 独占 GPU 后以 **ComfyUI 的 venv
   python** 运行 `pixal_job.py`（`SF_PIXAL_PYTHON` 可覆盖）。
3. `pixal_job.py` 提交 API 格式工作流到 ComfyUI，同时用同一个 `client_id`
   连接 `/ws`：ComfyUI 只把执行事件发给提交 prompt 的那个客户端。它把
   `nodeLabel / nodeIndex / nodeCount / step / steps / fraction` 写进
   `progress.json`，并逐行写 `inference.log`（节点切换时一行）。
4. runner 每 3 秒读取工作区快照（`result.json`、`progress.json`、日志尾部），
   把日志尾部写进 `outputs/<job>/inference.log`，`GET /api/jobs/<id>/log`
   直接返回它，页面每 3 秒刷新。
5. 完成后 runner 跑 `inspect_asset.py` 生成 `quality-report.json`，并下载
   `preview.glb`（~80k 面）与 `lod1.glb`（~20k 面）。页面里的查看器请求
   `?lod=1`（preview.glb，8 万面，约 3 MB），下载按钮给 `?lod=1` 和 `/export`。

依赖与注意：

* `worker/build_lods.py` 用 MeshLab 的保纹理二次误差简化（pymeshlab 装在
  `/opt/wm-data/pylibs`，`SF_PYMESHLAB_PATH` 可覆盖）：先把源网格导出成
  OBJ+贴图，再用 `meshing_decimation_quadric_edge_collapse_with_texture`
  简化，UV 不丢。pymeshlab 不可用时退回按顶点位置匹配 UV（贴图会拉花），
  再缺 `fast_simplification` 时 LOD 不生成，页面会退回拉取完整 GLB（很慢）。
* LOD 只带一张压缩过的 baseColor（JPEG q90，1024²），不带法线/金属度/AO，
  `lod1.glb` 约 1.1 MB、`preview.glb` 约 3 MB。
* LOD 响应头是 `Cache-Control: private, no-cache`，重新烘焙后刷新页面即可
  看到新文件。
* ComfyUI 单卡串行，任务用 `gpu.lock` 排队；排队期间 `progress.json` 还没生成，
  页面显示「等待 GPU（排队中）」。
* 质量档位只改采样步数、面数、贴图/AO/重网格分辨率（见 `QUALITY` 表），
  工作流节点数固定 48。

## 多视图（Pixal3D multiview）

- 模型 `diffusion_models/pixal3d_multiview_int8_convrot.safetensors`（5.2 GiB），
  用 `data/dl_pixal3d_parallel.py` 的多连接方式从 hf-mirror 下载。
- 工作流用 Comfy 自带模板 `3d_pixal3d_multi_views.json`，经 `tools/pixal3d/run_pixal3d.py`
  转成 API 格式后存为 `worker/pixal3d_mv_api.json`（57 节点）。
  关键节点：`LoadImage=364`、`Save3DAdvanced=372`，四个 `ImageCropV2=338/341/342/345`。
- 输入是 **1×4 转面图**（同一物体的四张视图横向等宽拼成一张）。模板自带的裁剪坐标
  只适用于它自己的示例图，worker 会按上传图的尺寸把裁剪框改成等宽四列。
  接口会拒绝宽 < 1.8×高 的图片。
- `pixal_job.py --mode multiview` 选择这套图；质量档位与单图共用 `QUALITY`
  （两套图的采样/烘焙节点 id 一致）。
- 队列键 `pixal-mv-v1:<digest>:<quality>`，runner 上传 `pixal3d_mv_api.json`。
- 这个模式不会自动生成转面图；需要用户提供（或先用图片模型生成四视图）。

### 自动转面图（auto 模式）

`POST /api/pixal-auto-jobs`，队列键 `pixal-auto-v1:<digest>:<quality>`。
worker 的 `--mode auto` 会：

1. 调 ComfyUI `POST /free`（`unload_models` + `free_memory`）把模型从显存卸载；
   **服务不停止**，下一次提交 prompt 时自动重载（首帧多几十秒）。
2. 用 SEVA（`/opt/wm/venv/bin/python /opt/wm/seva/run_a.py`，4 目标、360°、
   L_short 576、12 步）从单张照片生成环视帧，约 2–3 分钟、峰值约 7.6 GB。
   输入会先补白边把长宽比限制在 0.75–1.4：SEVA 的显存随画幅面积增长，
   竖长图（如 960×2460）会直接 OOM。
3. 从帧序列里等距取 4 张拼成 1×4 转面图，再走多视图工作流。

整个流程一次任务约 5–8 分钟（快速档）。SEVA 的 Python 环境是 `/opt/wm/venv`，
曾缺 `diffusers/open_clip_torch/roma/fire/colorama/splines/kornia/imageio/ninja/tyro`，
已按 Tsinghua 镜像补齐；根分区紧张时用 `TMPDIR=/opt/wm-data/tmp`、`--no-cache-dir` 安装。

## 贴图重投影（单图任务的正面增强）

`worker/project_texture.py` 在 Blender 4.2 里做（`--background`，不占显存）：

1. ComfyUI 用 BiRefNet 给输入照片抠出主体蒙版（`MaskPreview`，走本机 8188）。
2. 用抽面到 6 万面的副本人像，做 4 朝向 × 焦距/距离的剪影 IoU 搜索拟合输入相机；
   拟合分辨率跟随输入长宽比（横图/竖图都要处理）。
3. 用拟合相机在 Cycles（CPU，1 采样，`Raw` 视图变换）渲染 UV 通道；
   把原图主体像素按 UV 写进 base color 贴图，做膨胀补洞 + 羽化融合。
4. 用相同相机分别渲染「原贴图」和「融合后贴图」，与输入照片算平均色差（MAE）。
   **闸门**：剪影 IoU 低于 0.5，或融合后的 MAE 没有比原贴图好 2% 以上，就不保留重投影产物。

产物：`mvs/mesh-projected.glb`，以及用它再抽面得到的
`mesh-projected-lod1.glb` / `mesh-projected-preview.glb`。runner 完成任务时一并拉回；
接口 `GET /api/jobs/{id}/mesh-projected[?lod=1]`，前端预览右上角「重投影贴图」切换。

- 开关：`SF_PROJECT_TEXTURE=0` 关闭；Blender 路径 `SF_BLENDER`。
- 只对单图任务生效（多视图/自动转面图的输入是拼图，相机不成立）。
- 耗时：快速档约 1 分钟，标准档 2–3 分钟，高清档 3–5 分钟。
- 只替换正面可见区域，背面保留模型自己的贴图；解决“糊/颜色”，不解决“变形”。

## 模型资源直连（绕过香港转发）

GPU 主机没有公网 IP（eth0/eth1 都是 10.x），iptables 无法开放入站端口；
现成的做法是用 cloudflared quick tunnel（`sf-tunnel.service` 已经在给 18090 用）。

- `tools/gpu_asset_server.py`：只读资源服务，监听 18080，按任务 id + 文件名白名单，
  HMAC 签名（`SF_ASSET_SECRET`）且 1 小时过期，支持 CORS/Range。
  在主机上：`/root/asset_server.py`，由 `sf-assets.service` 启动。
- `sf-assets.service` 用 `cloudflared tunnel --url http://127.0.0.1:18080` 暴露到公网，
  当前地址形如 `https://<random>.trycloudflare.com`（重启会变）。
- 后端 deploy.env 配 `SF_ASSET_BASE`/`SF_ASSET_SECRET`/`SF_ASSET_TTL` 后，
  `/api/jobs/<id>/mesh`、`/mesh-projected`、`/export` 会 302 到该地址的签名 URL。
  浏览器直接从福州机房拉 GLB，香港只负责上传、任务接口和签名。

注意：quick tunnel 的域名不稳定；需要固定域名时，用 Cloudflare named tunnel
（需要账号和域名，例如 `gpu.scoil3.com`）替换 sf-assets.service 的启动参数。
