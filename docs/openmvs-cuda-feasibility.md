# OpenMVS 加速可行性诊断（A 机，2026-11-26）

> 结论先行：**CUDA 无法解决当前的慢**。唯一有 CUDA 实现的阶段（densify）已经在用 GPU
> 且只占 5% 耗时；占 95% 的三个阶段里，两个在 OpenMVS 上游完全没有 GPU 代码，
> 第三个（refine）的 CUDA 代码是 2013 年的 sm_20 PTX，在 CUDA 12 上已经加载不起来。
> 本文只记录实测证据与可选方案，**没有修改任何构建或源码**。

## 1. 耗时分布（实测，非估算）

来源：`/root/spatialforge-rebuild/jobs/86bc00af296d45dea88d35119a15d47f/timings.jsonl`
与同目录 `mvs/*.log` 里 OpenMVS 自带计时。输入 76 张照片，
配置 `densifyMaxResolution=2048, densifyResolutionLevel=1, profile=quality`。

| 阶段 | 实测耗时 | 占 MVS 总时 | GPU 状态 |
|---|---:|---:|---|
| densify | 61 s | 5% | **已用 CUDA**，深度图 76 张仅 12.8 s |
| reconstruct | 462 s | 36% | 二进制内 CUDA 核函数数 = **0** |
| refine | 408 s | 32% | CUDA 路径存在但加载失败，静默退回 CPU |
| texture | 343 s | 27% | 二进制内 CUDA 核函数数 = **0** |
| **MVS 合计** | **1274 s（21.2 min）** | | |

reconstruct 内部细分：`Delaunay tetrahedralization` 5,193,392 点 → 28,453,179 个四面体
/ 56,906,358 个面；`tetrahedras weighting completed (2m11s)`；
`Mesh reconstruction completed: 2468600 vertices, 4922502 faces (5m54s)`。
refine 产出 1,022,867 顶点 / 2,021,161 面（`6m45s`）。

## 2. 每个工具的真实 GPU 能力

`/usr/local/bin` 下的四个二进制都链接了 `libcuda.so.1` 和 `libgomp`，也都接受
`--cuda-device`，日志里都打印 `CUDA device 0 initialized: NVIDIA GeForce RTX 3080`。
**但"初始化设备"不等于"有 GPU 代码"**：

| 工具 | 嵌入的 CUDA 核函数 | 说明 |
|---|---:|---|
| DensifyPointCloud | 4 | `PatchMatchCUDA`：真实实现，正在生效 |
| ReconstructMesh | 0 | `--cuda-device` 是空壳选项，传了没有任何效果 |
| RefineMesh | 13（PTX） | 见下，加载失败 |
| TextureMesh | 0 | 同 ReconstructMesh |

ReconstructMesh / TextureMesh 的 `--cuda-device` 来自 OpenMVS 通用的 app 初始化，
与是否有 kernel 无关。所以**给这两个阶段"开 CUDA"在代码层面是不存在的操作**。

## 3. RefineMesh 的 CUDA 为什么是死代码

`libs/MVS/SceneRefineCUDA.cpp:53` 把 13 个 kernel 以**手写 PTX 字符串**内联在源码里：

```
static LPCSTR const g_szMeshRefineModule =
    ".version 3.2\n"
    ".target sm_20\n"
    ".global .texref texImageRef;\n"
    ".global .surfref surfImageRef;\n"
```

三个致命点：

1. `.target sm_20` —— Fermi 架构，**CUDA 9 起已移除支持**；本机是 CUDA 12.8。
2. `.version 3.2` —— PTX ISA 3.2 对应 CUDA 5.5（2013 年）。
3. `.texref` / `.surfref` —— 传统纹理/表面引用 API，**CUDA 12 已删除**，
   现代写法必须改用 texture object。

加载链路（`SceneRefineCUDA.cpp:2119`）：
`new CUDA::ModuleRT(g_szMeshRefineModule)` → `ptxJIT()` → `cuModuleLoadData()`。
模块无效时 `InitKernels()` 返回 false（`:2122`），`RefineMeshCUDA()` 返回 false，
而 `apps/RefineMesh/RefineMesh.cpp:241` 写的是：

```cpp
if (CUDA::desiredDeviceID < -1 || !scene.RefineMeshCUDA(...))
    // 退回 CPU 实现
```

**失败是静默的**，日志里没有任何提示。这解释了为什么管线明明传了 `--cuda-device 0`，
refine 仍然花了 408 s —— 那是 CPU 的时间。上游把默认值设成 `-2`（CPU）也正是因为
这条路径早已失修。

附带发现：安装的 RefineMesh 里多出一个上游没有的 `.entry ComputeFaceNormal`，
来自本仓库 `worker/MeshCompactionCUDA.cu` 与 `worker/Mesh.remote.h` 的改动，
说明之前已经有人在这个方向尝试过一轮。

## 4. 另一个发现：densify 的 kernel 不是为本机架构编译的

`libs/MVS/CMakeLists.txt:46`：`set_target_properties(MVS PROPERTIES CUDA_ARCHITECTURES "50;72;75")`。
RTX 3080 是 **sm_86**，不在列表里。`cuobjdump` 确认二进制里只有
`.target sm_50 / sm_72 / sm_75`，没有 sm_86 cubin，运行时靠驱动 JIT 兼容。
改成 `CUDA_ARCHITECTURES=86` 可以拿到原生 Ampere 代码，但 densify 只占 5%、
深度图本身只有 12.8 s，**绝对收益很小**。

## 5. 可选方案（按性价比排序）

### 方案 A：CPU 侧的低风险优化（推荐先做）
- 当前 CUDA 构建的编译参数是 `-O3 -DNDEBUG`，**没有 `-march=native`**。
  reconstruct 的热点是 CGAL Delaunay 与图割，属于访存/分支密集，开 native AVX2 通常有个位数到 15% 的收益。不加 `-ffast-math`，保持 IEEE 语义。
- 管线设 `OMP_NUM_THREADS=10`，但本机 `nproc=8`，OpenMP 循环被超额订阅。
- 预期：整体 10~20%，质量风险接近零。
- 代价：一次重编译（约 2.5 GB 磁盘、20~40 min）。

### 方案 B：为 ReconstructMesh 的四面体权重写 CUDA kernel
- 目标是实测 2m11s 的 `tetrahedras weighting`（占总时 17%）。
  该步是沿每条视线穿越四面体累加权重，天然并行。
- 难点：CGAL 的三角化是指针结构，必须先摊平成 GPU 友好的数组。
- 质量影响：只有浮点累加顺序变化，几何结论不变。需要 A/B 验证。
- 注意：reconstruct 剩余的 ~3m43s 是 Delaunay 构建 + Boykov-Kolmogorov 最大流 +
  网格提取，**这些不适合 GPU**，GPU 最大流会改变割集进而改变网格，不建议碰。
- 预期：总时 -15% 左右。工作量中等偏大。

### 方案 C：把 RefineMesh 的 13 个 kernel 从 PTX 移植成现代 CUDA C++
- 收益最大（32%），工作量也最大：13 个 kernel，texref 全部要改成 texture object。
- refine 是迭代光度优化器，数值变化会直接反映到网格，**必须做严格 A/B**。

### 方案 D：不碰 CUDA，改规模（需要产品决策，不是纯技术问题）
当前 reconstruct 的成本由点数驱动：519 万稠密点 → 2845 万四面体。
最终产物 1,022,867 顶点 / 2,021,161 面 / `mesh.glb` **147 MB**。
如果下游能接受更轻的网格，调 `--min-point-distance` / `--target-face-num` /
`--decimate` 能让 refine 和 texture 同时大幅变快。这是**明确的质量换速度**，
与"保证质量"的约束冲突，所以列在这里仅供权衡，不单方面执行。

## 6. 执行任何方案前的前置条件

1. **磁盘**：根分区 48 GB，已用 41 GB，**仅剩 5.3 GB**。一次重编译约需 2.5 GB，
   一次 76 图复现还要 1.5~2 GB。可回收项：
   `/root/openMVS-2`（1.5 GB，Nov 25 的 CPU 构建，与 `/usr/local/bin/OpenMVS` 的
   二进制逐字节同大小，冗余）、两个历史作业的 `mesh.glb`（196 MB + 152 MB）。
   `/opt/wm/weights` 占 8.7 GB，是 SEVA 权重，不应删。
2. **A/B 必须隔离**：`worker/mvs_pipeline.sh:127` 的 `has_opt()` 会探测 `--help`，
   一旦新二进制暴露新选项，四个阶段的命令行会**同时改变**，污染对比。
   新构建要装到独立前缀（如 `/opt/mvs-cuda/bin`），用 `SF_MVS_DIR` 切换，
   **不要覆盖 `/usr/local/bin`**。
3. **可复现的基准输入已具备**：`data/reconstruction-inputs/44c0fa1f…zip`（76 张，
   144 MB）就是上表那次作业的输入，本地有副本；质量基线是该作业的
   `mesh.glb`（141 MB，2,021,161 面）。
4. **质量度量用现成工具**：`worker/inspect_asset.py` 产出
   triangles / vertices / degenerateTriangles / uvTriangles / bounds；
   几何偏差用 `worker/evaluate_scan.py` 对比新旧 PLY。

## 7. 本次诊断用到的只读脚本

全部位于 `tools/mvs/`，均不修改远端状态：
`probe_build.sh`（二进制与 cmake 缓存）、`probe_cuda_tools.sh`（逐工具 CUDA/OpenMP）、
`probe_timings.sh`（各阶段实测耗时）、`probe_logs.sh`（GPU 是否真的介入）、
`probe_bench_inputs.sh`（可复现输入）、`probe_buildability.sh`（工具链与磁盘）、
`probe_kernelrt.sh` 与 `probe_refine_module.sh`、`probe_refine_ptx.sh`（refine PTX 取证）。
