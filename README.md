# Scoil3

Independent rebuild. Model inference runs exclusively on the existing remote
server; the local API validates inputs, persists tasks and receives artifacts.

## Run

For a portable deployment of the web app and map-to-GLB service, see
[Docker deployment](docs/docker-deployment.md).

To run prompt workflow reconstruction on the local computer, use COLMAP with
`FeatureExtraction` and `FeatureMatching` options and OpenMVS 2.4. On Windows:

```powershell
./run_local_3d.ps1 -Colmap 'D:\path\to\colmap.exe' -OpenMvs 'D:\path\to\openmvs'
```

Open `http://127.0.0.1:8021/#/generate`. Prompt-to-image uses the configured
image provider. The same page can import an existing 2×2 contact sheet at
least 1024 pixels on each axis. COLMAP calibration, OpenMVS reconstruction and
the textured GLB export run locally. Outputs and diagnostic logs are stored
under `data/outputs/<job-id>/`. At least four views must register for a
four-view sheet. Inspect the exported model for gaps in occluded surfaces.

Install `requirements.txt` in a Python environment, then start the API:

```powershell
python -m uvicorn app.main:app --host 127.0.0.1 --port 8010
```

Frontend (React 18 + R3F + Vite + TS + Tailwind):

```powershell
cd frontend
npm run dev      # http://localhost:5173, /api proxied to :8010
npm run build    # outputs dist/, served by the API at /
```

The API serves `frontend/dist` at `/` when present; legacy pages remain at
`/classic` (old viewer) and `/studio-classic` (old workbench).

Set `SF_REMOTE_PASSWORD` in the runner environment, then start the queue
consumer (it processes reconstruction jobs submitted from the web):

```powershell
python -m app.runner
```

The general worker defaults to GPU server A at `ip.fz8.suanlix.cn:17348`.
Override it with `SF_REMOTE_HOST`, `SF_REMOTE_PORT`, and the verified
`SF_REMOTE_HOSTKEY` fingerprint. Server B is disabled by project instruction;
do not fail over to it. Keep credentials in the process environment; do not put
them in launch scripts or diagnostic logs.

## Pages

### Aliyun image generation

`/#/generate` can use Alibaba Cloud DashScope independently of the remote GPU.
Copy `.env.example` to `.env` and set `DASHSCOPE_API_KEY` (or provide the key
through the server process environment). The API loads `.env` on startup;
restart the server after changing it. Local `.env` is ignored by Git.

Use `SF_IMAGE_PROVIDER=aliyun` and `SF_IMAGE_MODEL=qwen-image-2.1-turbo`.
`SF_ALIYUN_BASE_URL` defaults to `https://dashscope.aliyuncs.com/api/v1`
(Beijing); the key and endpoint must belong to the same region. A workspace
endpoint can also be configured here, including its `/api/v1` path.

One synchronous request generates a 1536 × 1024 four-camera contact sheet;
the API downloads it and saves four 768 × 512 PNG crops using the existing
batch response. This preserves the preview/import/reconstruction flow, but
does not validate multi-view geometry. Aliyun errors are reported directly;
this provider never falls back to SSH or the B server.

Contract: [Alibaba Cloud Qwen Image API](https://help.aliyun.com/zh/model-studio/qwen-image-generation-and-editing-api-reference).
Local regression checks: `python -m pytest tests/test_aliyun_images.py -q`.

| URL | 说明 |
|---|---|
| `/` | React 首页(hero 直播真实重建模型 + 实时统计) |
| `/#/studio` | 3D 工作台:资产库、变换操纵杆、素模/线框、场景导出 GLB、上传重建 |
| `/#/worlds` | 自部署 3D 重建:DUSt3R / gsplat 点云、SPZ 与真实网格浏览;不展示全景深度伪 3D |
| `/classic` | 旧版单页(viewer + 任务列表) |
| `/docs` | FastAPI OpenAPI 文档 |

## World reconstruction (self-hosted only)

**不连接任何第三方 API。** 世界、场景、LLM 全部由自部署模型在自有 GPU 服务器上
运行(SSH 访问,模型不对外暴露)。禁止新增任何云端推理调用(OpenAI/GLM/DeepSeek/
Marble/World Labs 等)及其环境变量。

Worlds are produced by our own GPU
pipeline (DUSt3R poses + dense point cloud, gsplat optimisation) and served
from disk:

- `app/local_world.py` exposes `GET /api/local-worlds` and
  `GET /api/local-worlds/{id}/files/{name}` (path-traversal guarded).
- The Worlds page submits prompt jobs with `POST /api/local-worlds/generations`
  and polls `GET /api/local-worlds/generations/{id}`. This local API is only the
  browser-to-worker control path. Its process needs `SF_REMOTE_PASSWORD`; jobs
  run `tools/orbit_world.py`, which invokes the self-hosted model over SSH. No
  remote inference HTTP API is used.
- Each world is a directory under `data/local-worlds/<id>/` with a
  `world.json` (metadata) plus the point-cloud / splat asset.
- The viewer (`frontend/src/pages/LocalWorld.tsx`) parses the PLY in the browser
  and renders it as an interactive point cloud; trained gaussian splats (SPZ)
  use the same route.

Single-view image/depth 2.5D generation and panorama-shell rendering are not
part of the product. Prompt-generated worlds must use a multi-view 3D pipeline.

已删除的第三方接入(不再保留代码与文档):World Labs Marble 集成(`app/worlds.py`、
`world_qa.py`、`WLT_API_KEY`、预算/计费账本)、OpenAI 兼容云端 LLM(`SF_LLM_URL` /
`SF_LLM_KEY` / `SF_LLM_MODEL`)、对应的规划与文档。


## Pipeline quality knobs (mvs_pipeline.sh env)

| Env | 默认 | 说明 |
|---|---|---|
| `SF_UNDISTORT_MAX_SIZE` | 2048 | 去畸变上限 |
| `SF_DENSIFY_MAX_RESOLUTION` | 2048 | 深度图上限 |
| `SF_SIFT_MAX_SIZE` | 3072 | 特征上限 |
| `SF_CLOSE_HOLES` | 0 | 小孔封堵阈值(标准重建路径) |
| `SF_FUSE_VIEWS` | 3 | 深度融合视图数 |
| `SF_GPU_RECONSTRUCT` | 1 | 1=自研 Surface Nets,0=标准 ReconstructMesh |
| `SF_GPU_RESOLUTION` | 512 | Surface Nets 体素分辨率(1024 需 ~6GB,2048 需 ~49GB 会失败) |
| `SF_TEXTURE_DEVICE` | 0 | GPU 纹理;`-2`=强制 CPU |
| `SF_TEXTURE_TIMEOUT_SECONDS` | 1200 | 纹理阶段超时 |

Texture stage auto-drops views whose frustum selects no faces (garbage poses)
with a logged warning; other GPU failures still fail fast per design.

## Verified

- 2026-11-10: first remote TripoSR inference + local GLB retrieval.
- 2026-11-13: React Studio delivered; texture pipeline repaired (UB crash +
  fake CPU fallback removed); gerrard-hall 100×21MP end-to-end at internal
  resolution 3072 (2.96M faces, 100% UV, issues: []).
- 2026-11-13: pure-GPU reconstruct+texture verified on remote-real scene
  (23s end-to-end); garbage-pose views auto-dropped with warnings.

The original eight-week stage gates remain the delivery plan. The first stage
requires 30 rights-cleared test images spanning asset categories, three
verified UE examples and measured runtime/memory data. Existing building
photos alone do not satisfy that test set.

## Current remote connectivity (2026-11-21)

The prompt-to-3D orbit-world pipeline uses A/4090; the B server is reserved for
the OpenMVS reconstruction worker.
From the current workstation, TCP connections open but both SSH endpoints time
out before the protocol banner; no authentication completed. Read-only health
requests to port 8080 return empty responses on both hosts. Docker, GPU,
software versions, and deployed revisions therefore remain unverified.

## 生成视图重建

在装有 COLMAP、OpenMVS 和 Python（NumPy、Pillow）的 GPU worker 上执行。用 `COLMAP_BIN` 和 `OPENMVS_BIN` 指向 COLMAP 可执行文件与 OpenMVS 的二进制目录；3DGS 分支还需要 CUDA 版 PyTorch、SciPy 和带 DefaultStrategy 的 gsplat（例如 1.5.3）。

```bash
bash tools/reconstruct_generated_views.sh /path/to/job/views /path/to/new-job both
```

输入目录包含 `rings.json` 和原始图像，默认要求 126 张。可选产物为 `mesh`、`splat` 或 `both`。COLMAP 从图像校准相机，并把总注册率、逐圈注册率和三角化点数写入 `calibration/calibration.json`。当前试运行门槛为总注册率 90%、每圈 75% 和至少 100 个稀疏点。GLB 输出到 `mesh/mesh.glb`，3DGS 输出到 `splat.ply`，每个留出视角的 PSNR 写入 `splat-metrics.json`，源图与对应渲染保存到 `holdout/`。交付前仍需检查转角处几何、遮挡和贴图。

整景漫游可以使用单独环境中的官方 LucidDreamer，以下入口调用已有 SDXL 锚点生成器和 LucidDreamer 的图像修复与 3DGS 流程。传入 `--anchor` 可直接复用已选定的构图。

```bash
python tools/generate_scene_splat.py --prompt "江南古镇石桥与临水街道" \
  --luciddreamer /path/to/LucidDreamer --dreamer-python /path/to/lucid-env/bin/python \
  --out /path/to/new-scene
```

LucidDreamer 入口在 `generation.json` 记录 PLY 和相机轨迹类型。它使用自己的视角生成过程。现有 126 张图继续走 COLMAP、OpenMVS 和 gsplat 的共享相机流程。

## 提示词生成 3D

首页和工作台的「提示词生成 3D」入口打开 `/#/generate`。服务端可以通过 `SF_IMAGE_PROVIDER` 选择 `openai` 或 `gemini`。OpenAI 读取 `OPENAI_API_KEY`（默认模型 `gpt-image-2`），Gemini 读取 `GEMINI_API_KEY` 或 `GOOGLE_API_KEY`（默认模型 `gemini-3.1-flash-image`）。默认 `auto` 依次选择有密钥的 OpenAI、有密钥的 Gemini 和已安装的远程图片网关。也可显式设置 `SF_IMAGE_PROVIDER=gateway`。`SF_IMAGE_MODEL` 可覆盖当前服务商的图像模型。密钥只配置在 FastAPI 进程。前端展示四个方向的 PNG，确认后提交现有 OpenMVS 队列。生成图以 PNG 归档，runner 继续处理校准、网格与纹理。任务完成后可在浏览器打开 GLB。

远程网关复用本机图片工具的 `client-config.json` 和同目录的 `gateway-ca.crt`，也可通过 `SF_IMAGE_GATEWAY_CONFIG` 指定配置路径。网关模式用一次文生图生成 2×2 的四视角图集，再按格裁出四张 PNG。客户端需要能直连网关并通过其证书校验。

四个视角的方向是图像生成目标。实际相机位姿仍由 COLMAP 解算，模型的侧后方覆盖以重建结果为准。
