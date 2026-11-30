# 交接任务书：把「照片 → 带纹理的纯 3D 网格」这条链路跑通

> 给接手的 AI / 工程师。所有路径、命令、已知错误都是实测结果，可直接复制执行。
> 目标不是"看起来像 3D"，而是**可导入 UE 的三角网格 + UV + 纹理 + 几何报告**。

---

## 0. 一句话目标

用 `worker/mvs_pipeline.sh`（COLMAP SfM → OpenMVS Densify/Reconstruct/Refine/Texture）对
**已有的 128 张真实照片**跑出高质量网格，并在本地页面 `/worlds` 里可查看、可下载。

---

## 1. 机器与凭据

### A 机（唯一授权的 GPU 目标，有照片）
```
host: ip.fz8.suanlix.cn   port: 17348
user: root                password: <见本机环境变量 SF_REMOTE_PASSWORD，勿入库>
```
- Ubuntu 22.04，8 vCPU / 47 GB RAM / 48 GB 磁盘（剩余约 5 GB）
- GPU: RTX 3080 10 GB，driver 580.178.04，CUDA toolkit 12.8 在 `/usr/local/cuda-12.8`
- Python: `/opt/wm/venv`（3.10.12，torch 2.7.1+cu128）
- **状态（2026-11-25）：端口可连，但 SSH banner 后服务端立即关闭连接；GPU 任务目前无法提交。恢复后先只读检查。**

### B 机（停用）
```
host: 154.95.65.184      port: 22
user: root               password: <见本机环境变量 SF_REMOTE_PASSWORD，勿入库>
```
- Ubuntu 24.04，12 vCPU / 94 GB RAM / 49 GB 磁盘（剩余约 9 GB）
- GPU: RTX 4090 **24 GB**，driver 580.178.04
- Python: `/opt/wm/venv`（3.12.3，torch 2.7.1+cu126，gsplat 1.5.3）
- 已装 COLMAP 3.9.1（apt，**无 CUDA**）
- 用户已要求所有远程 GPU 工作只用 A；不要连接 B、不要把数据或任务切到 B。

### 本地（Windows，开发机）
```
项目: D:\AI\Scoil3
后端: 由 run_server.py 启动，监听 127.0.0.1:8012
前端: frontend/（Vite + React + three.js），构建产物在 frontend/dist
接口: /api/local-worlds, /api/jobs, /api/reconstruction/jobs, /api/health
```

---

## 2. 输入数据（已在 A 上，不用重传）

```
/opt/wm/data/real128/originals/     128 张，3072×2304，共 234 MB   ← 原图
/opt/wm/data/real128/images/        128 张，1600×1200，共 84 MB    ← 半分辨率
/opt/wm/data/real128/colmap/        已跑完的 COLMAP 结果
  ├── database.db
  ├── sparse/0/                     二进制模型，128/128 注册，重投影误差 0.28 px
  └── sparse_txt/                   TXT 模型（cameras.txt / images.txt / points3D.txt）
      cameras.txt 内容：
      1 OPENCV 1600 1200 1334.90 1340.74 800 600 -0.0337 0.0330 -0.00075 -0.00038
```

**数据本身的天花板**（必须知道，否则会误判质量问题）：
这 128 张是同一段 **4 秒视频连续帧**，相机间距中位数 **0.21 m**，轨迹仅 8.85×1.9×5.9 m，
对着几十米宽的建筑 → 视差≈0。因此任何重建方法（3DGS 留出 PSNR 18.3 dB、SDF 网格碎片化）
都受限。**要显著更好必须重拍**（环形 + 多高度 + 400–800 张 + 固定曝光）。

---

## 3. 代码现状（本地项目里）

```
worker/mvs_pipeline.sh         ← 核心，opencode 写的质量档管线（要修路径，见 §4-T2）
app/main.py                    ← FastAPI，已注册 /api/jobs 等
app/local_world.py             ← /api/local-worlds 列表与文件服务
frontend/src/pages/LocalWorld.tsx  ← /worlds 页面（3D 查看器）
tools/                         ← 只剩 3DGS/SV3D 相关脚本（与本次任务无关）
```

**已被要求删除、不要恢复的东西**（用户明确否掉）：
```
make_panorama.py / pano_to_mesh.py / verify_cylinder.py   ← 180° 全景 → 位移柱面（2.5D 壳）
prompt_pipeline.py / app/prompt_worlds.py                 ← 提示词 → 全景链路
mesh_sdf.py / mesh_from_points*.py / bake_texture.py      ← 点云 SDF / 简易烘焙
```
`/api/prompt-worlds` 现在返回 404 是预期行为。

---

## 4. 待办任务（按顺序做）

### T1. 在 A 上编译出 OpenMVS（阻塞项）

`worker/mvs_pipeline.sh` 需要的二进制**在 A 和 B 上都不存在**：
```
/usr/local/bin/colmap-cuda                       缺（A 只有 /usr/bin/colmap，无 CUDA）
/root/openMVS-2/build-linux/bin/{DensifyPointCloud,ReconstructMesh,RefineMesh,TextureMesh}  缺
/root/miniforge3/envs/sf/bin/python              缺
```

**已经推进到的状态**（A 上）：
```bash
/opt/wm/src/openMVS_gh/     # git clone https://github.com/cdcseacave/openMVS.git（GitHub 在 A 上可达，约 120 KB/s）
/opt/wm/src/vcg_try/        # github.com/cnr-isti-vclab/vcglib（vcglib 本体）
/opt/wm/src/HalfMesh/       # github.com/cdcseacave/HalfMesh（配置失败：缺 tinyply）
/opt/wm/src/tinyply/        # github.com/ddiakopoulos/tinyply（已编译，缺 CMake config）
/opt/wm/src/PoseLib/        # 已编译安装到 /usr/local
```

**已装好的依赖**：
```
apt: build-essential libeigen3-dev libopencv-dev libcgal-dev libglew-dev libboost-all-dev
    libnanoflann-dev libfreeimage-dev libgoogle-glog-dev libcereal-dev nlohmann-json3-dev
    libceres-dev libsuitesparse-dev libtinyxml2-dev
pip(/opt/wm/venv): cmake==3.28.3（系统 cmake 3.22 太老，OpenMVS 要求 ≥3.24）
手写安装: TinyEXIF（jsdelivr 取源码 + 手写 config）、TinyNPY（头文件）、PoseLib、tinyply（库+头文件）
```

**剩余步骤（照抄即可）**：
```bash
# 1) 给 tinyply 补 CMake config
mkdir -p /usr/local/lib/cmake/tinyply
cat > /usr/local/lib/cmake/tinyply/tinyplyConfig.cmake <<'EOF'
if(NOT TARGET tinyply::tinyply)
  add_library(tinyply::tinyply STATIC IMPORTED)
  set_target_properties(tinyply::tinyply PROPERTIES
    IMPORTED_LOCATION "/usr/local/lib/libtinyply.a"
    INTERFACE_INCLUDE_DIRECTORIES "/usr/local/include")
endif()
set(tinyply_FOUND TRUE)
EOF

# 2) HalfMesh 需要的三个头文件库
curl -sfL -o /usr/local/include/tiny_gltf.h \
  https://cdn.jsdelivr.net/gh/syoyo/tinygltf@release/tiny_gltf.h
curl -sfL -o /usr/local/include/BS_thread_pool.hpp \
  https://cdn.jsdelivr.net/gh/bshoshany/thread-pool@master/include/BS_thread_pool.hpp
mkdir -p /usr/local/include/fast_float
for f in fast_float.h float_common.h ascii_number.h parse_number.h decimal_to_binary.h bigint.h digit_comparison.h; do
  curl -sfL -o /usr/local/include/fast_float/$f \
    https://raw.githubusercontent.com/fastfloat/fast_float/main/include/fast_float/$f
done

# 3) 编 HalfMesh
cd /opt/wm/src/HalfMesh && rm -rf build && mkdir build && cd build
cmake .. -DCMAKE_BUILD_TYPE=Release -DCMAKE_INSTALL_PREFIX=/usr/local && make -j8 && make install && ldconfig

# 4) 编 OpenMVS（注意：-DOpenMVS_USE_CUDA=OFF，大小写必须一致；
#    A 上 colmap 无 CUDA，OpenMVS 用 CPU 即可）
cd /opt/wm/src/openMVS_gh && mkdir -p build && cd build
cmake .. -DCMAKE_BUILD_TYPE=Release -DVCG_ROOT=/opt/wm/src/vcg_try -DOpenMVS_USE_CUDA=OFF
make -j8 && make install && ldconfig

# 5) 验收：四个二进制存在
for b in DensifyPointCloud ReconstructMesh RefineMesh TextureMesh; do
  printf '%-20s ' $b; ls /usr/local/bin/$b >/dev/null 2>&1 && echo OK || echo MISSING
done
```

**编译时可能继续缺包**：报 `Could not find a package configuration file provided by "X"`
就装/编 X 再重配。已知历史坑：
- `halfmesh`、`tinyply`、`TinyEXIF`、`TinyNPY`、`PoseLib`、`Ceres`、`nlohmann_json`
- 变量名大小写：`OpenMVS_USE_CUDA`（不是 `OPENMVS_USE_CUDA`）
- 新版 vcglib 与 OpenMVS v2.0 不兼容（会报 `TriEdgeCollapse::Init` / `BoundaryWeight`），
  所以必须用 `openMVS_gh`(master) + `vcg_try`(cnr-isti-vclab/vcglib master) 这一对

### T2. 修 `worker/mvs_pipeline.sh` 的写死路径

文件开头附近有：
```bash
COLMAP=/usr/local/bin/colmap-cuda
MVS=/root/openMVS-2/build-linux/bin
PY=/root/miniforge3/envs/sf/bin/python
```
改成（A 的实际情况，并保留环境变量覆盖）：
```bash
COLMAP="${SF_COLMAP:-/usr/bin/colmap}"
MVS="${SF_MVS_DIR:-/usr/local/bin}"
PY="${SF_PYTHON:-/opt/wm/venv/bin/python}"
```
注意：`/usr/bin/colmap` **没有 CUDA**，所以：
- `patch_match_stereo`（COLMAP 稠密）不可用 → 稠密必须走 OpenMVS `DensifyPointCloud`（CPU，可用）
- 脚本里 `SF_GPU_RECONSTRUCT` 要设 0（quality 档默认已是 0）

### T3. 跑一次 quality 档重建（128 张）

管线要求工作区里有一个 `source.zip`：
```bash
WS=/opt/wm/data/jobs/real128-x
mkdir -p $WS/images
cd /opt/wm/data/real128/originals && zip -q -r $WS/source.zip .
SF_PROFILE=quality \
SF_COLMAP=/usr/bin/colmap \
SF_MVS_DIR=/usr/local/bin \
bash /root/mvs_pipeline.sh $WS
# 断点续跑：第二个参数指定阶段
# bash /root/mvs_pipeline.sh $WS densify   # features|matching|mapping|undistort|interface|densify|reconstruct|refine|texture
```
产出（在 `$WS` 下）：
```
$WS/undistorted/          去畸变影像与 COLMAP 模型
$WS/mvs/scene.mvs         OpenMVS 工程
$WS/mvs/scene_dense.ply   稠密点云
$WS/mvs/scene_mesh.ply    原始网格
$WS/mvs/scene_refined.ply 精化网格
$WS/mvs/scene_textured.obj/mtl/png   最终带 UV + 纹理的网格
$WS/result.json  progress.json  timings.jsonl  warnings.txt  inference.log
```
**先跑 20 张做冒烟测试**（`DensifyPointCloud` 很吃 CPU 和时间，128 张全量可能数小时）：
把 20 张放进 zip，确认整条链跑通、有纹理输出，再跑全量。

### T4. 把结果接回本地页面

1. 把 `scene_textured.*` 拉回本地：
```
D:\AI\Scoil3\data\local-worlds\<id>\mesh.glb  （或 obj+mtl+png）
```
2. 写 `world.json`（参考现有 `data/local-worlds/*/world.json` 字段）：
```json
{
  "name": "红砖楼 · OpenMVS 网格",
  "source": "COLMAP + OpenMVS (quality)",
  "provider": "local",
  "kind": "mesh",
  "quality": "unreviewed",
  "qualityReason": "按 docs/quality-rebuild-plan.md，未经 UE 实测，不授予 accepted",
  "faces": 0, "verts": 0, "glbMB": 0,
  "camera": [0, 3, 12], "target": [0, 0, 0],
  "scaleCalibrated": false
}
```
3. 打开 `http://127.0.0.1:8012/#/worlds?w=<id>` 验证可旋转、纹理正确。

### T5. A 暂不可用时

B 机过去测试有 4090，但用户已明确停用；不得作为自动故障转移目标。
当前 A 的端口测试结果：
```
本地→A：TCP 端口可连；SSH banner 后由服务端关闭连接（2026-11-25，3 次）
```
因此先暂停远程任务；不反复刷连接、不切换到 B。待 A 的 SSH 服务恢复后按 §6 重试。

---

## 5. 验收标准（来自 `docs/quality-rebuild-plan.md`）

必须产出并一起交付：
1. **原始网格** `scene_mesh.ply`（不清理）
2. **清理网格** `scene_refined.ply`
3. **纹理** `scene_textured.obj/.mtl/.png`
4. **几何报告**：顶点数/面数/连通块数/是否水密/包围盒/纹理尺寸
5. **失败记录**：哪些阶段重试过、哪些图片没注册、`warnings.txt` 内容
6. 状态标 `unreviewed`，**不得**自行标 `accepted`
7. `scaleCalibrated=false`（没有尺寸参照）
8. 不得只保留最大连通组件（栏杆/天线等真实细节可能是独立组件）
9. 不得用 AI 补出的视角当测量证据

---

## 6. A 的 SSH 不稳的处理方式

A 过去间歇性返回 `Error reading SSH protocol banner`；2026-11-25 的现状是远端主动关闭连接。只有在用户确认 A 恢复后才用**有限重试**，不要循环刷连接：

```python
# 关键点：paramiko 5.x 的 Transport.connect 不再接受 timeout/banner_timeout
import socket, time, paramiko

def connect(host, port, user, pwd, tries=10):
    for i in range(1, tries + 1):
        try:
            sock = socket.create_connection((host, port), timeout=25)
            sock.settimeout(25)
            t = paramiko.Transport(sock)
            t.banner_timeout = 30
            t.auth_timeout = 30
            t.connect(username=user, password=pwd)
            return t
        except Exception as e:
            print(f"attempt {i}: {type(e).__name__}")
            time.sleep(min(30, 5 * i))
    raise RuntimeError("unreachable")
```

给 A 灌脚本（传输不稳时）用**单通道 base64**，不要用 SFTP 循环：
```bash
printf '%s' '<base64>' >> /root/x.b64   # 分块写，每块 60 KB
base64 -d /root/x.b64 > /root/x.sh
nohup setsid bash /root/x.sh > /root/x.log 2>&1 < /dev/null &
```
现成工具：`tools/remote_bootstrap.py`（本地执行，自带重试与 base64 注入）。

---

## 7. 明确不要做的事

- ❌ 不要恢复 180° 全景 → 位移柱面（用户明确否决：那是 2.5D 壳，不是 3D）
- ❌ 不要用"降分辨率/降采样"换显存（用户明确否决：要效果不要省内存）
- ❌ 不要用点云 SDF / marching cubes 代替摄影测量网格
- ❌ 不要把 3DGS 当作 UE 交付物（只能作为视觉对比）
- ❌ 不要在 A↔B 直传上再浪费时间（已实测三条通道全断）

---

## 8. 交付物清单（交接时应该存在）

```
A:/usr/local/bin/{DensifyPointCloud,ReconstructMesh,RefineMesh,TextureMesh}
A:<WS>/mvs/scene_textured.obj + .mtl + .png
A:<WS>/result.json + timings.jsonl + warnings.txt + inference.log
本地:D:\AI\Scoil3\data\local-worlds\<id>\{mesh.glb, world.json}
本地:http://127.0.0.1:8012/#/worlds?w=<id> 可正常查看
```
