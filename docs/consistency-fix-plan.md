# 多视角一致性修复计划（待网络恢复后执行）

> 目标机已切换为 **A**（`ip.fz8.suanlix.cn:17348`）；B 机停用，不再连接。
> 2026-11-25 检查：A 的 TCP 端口可连，但 SSH banner 后远端立即断开（3 次），GPU 任务暂不能提交。
> 本文档和脚本是为恢复后准备的，不会自动运行任何远程任务。

---

## 1. 问题

SV3D-p、Zero123++ 这类模型是**逐视角独立生成**的，相邻视角之间没有共同的几何约束。
后果：

- OpenMVS 收到的图像互相对不上，稠密化和网格化出现碎片、薄片、空洞。
- 3DGS 训练时，不同视角的同一物体位置不一致，留出视角 PSNR 上不去。
- 调训练参数只能改善一部分，不能消除根因。

已有证据：
- 单圈 21 帧拼图（`C:\AI\tmp\eq21_sheet.png`）中可见跨视角漂移。
- 本地 `openmvs-refined` 预览 GLB 只有 35 万级顶点的薄壳，大量游离碎片。

---

## 2. 修复思路

把「每个视角独立生成」改成「**一份几何，多视角投影**」：

```
hero 图像 ──► 深度图（单目或多视角深度模型）
           │
           ├─► depth_warp_views.py：按统一深度 + 已知位姿做 z-buffer 前向投影
           │      → 每个视角的颜色图 + 观测掩码（掩码为 0 的是空洞）
           │
           ├─► （可选）局部补全：只对空洞区域做 inpainting，并标记为「生成」
           │
           ├─► consistency_gate.py：粗筛（相邻视角 NCC + 内点率）
           │      → 只回答「是不是同一个场景」，不构成一致性证明
           │
           └─► reprojection_check.py：决定门禁（深度重投影，逐对比较）
                  → 任一相邻对不过就停，不进入 poses_to_colmap / OpenMVS
```

关键点：
- 所有视角共享同一个深度，几何一致性由构造保证，不靠模型「记住」。
- 空洞不隐藏，写进掩码。空洞比例超过阈值的视角会被标记。
- 补全内容是幻觉，不能当作测量证据。
- **门禁的判定权在重投影检查上**。相邻视角 NCC / 内点率对「物体挪位置」不敏感，
  实测证据见 `docs/consistency-gate-calibration.md` 第 2 节。

**这个方法的上限**：只能还原 hero 图能看到的表面。转角很大时会露出大片空洞，
这些区域无论怎么补都只是猜测。所以它能解决「视角之间打架」，解决不了「背面是什么」。

---

## 3. 需要修改 / 新增的文件

| 文件 | 状态 | 说明 |
|---|---|---|
| `tools/depth_warp_views.py` | **已写，已本地测试** | z-buffer 前向投影；深度边界按相对梯度剔除，非有限深度不再污染梯度 |
| `tools/consistency_gate.py` | **已写，已本地校准为粗筛** | 只做「同一场景」粗筛；分辨率无关；F/H 双模型取优；内点率不能当一致性证明 |
| `tools/reprojection_check.py` | **已写，合成数据验证** | 决定门禁：逐对深度重投影，任一相邻对不过即 fail；阈值基于合成扫描，尚未在生成数据上校准 |
| `tools/synthetic_gate_experiment.py` | **已写，已运行** | 真值已知的漂移灵敏度实验（含内置光栅化器） |
| `tools/make_synthetic_views.py` | **已写，已运行** | 生成带深度与位姿的合成多视角夹具 |
| `tools/gate_sensitivity.py` | **已写，结论为负** | 对真实照片加平滑形变，证明相邻 NCC 对局部漂移不敏感 |
| `tools/recover_zip_images.py` | **已写，已运行** | 从不完整 zip 的 local header 恢复图片（76 张） |
| `tools/test_depth_warp.py` | **已写，通过** | 深度边界剔除与 CLI 输出的自检 |
| `tools/test_gate_separation.py` | **已写，通过** | 回归测试：粗筛放过 0.4 m 漂移、重投影门禁拦住 |
| `docs/consistency-gate-calibration.md` | **已写** | 全部校准数字、证据边界、复现命令 |
| `tools/remote_consistency_baseline.sh` | **已写，未远程运行** | A SSH 恢复后对现有数据做粗筛 |
| `tools/sv3d_p_sample.py`（本地） | 旧实验 | 本轮切换到 A；先做真实照片 MVS，不恢复 SV3D 生成链路 |
| `tools/poses_to_colmap.py`（本地） | 已有本地修正版 | A 上如需生成位姿文件，再核对 A 端脚本 |
| `C:\AI\tmp\gen128.sh` | 旧实验脚本 | 当前 A 主路线不依赖它 |
| `app/local_world.py` | **已修，已验证** | `_world_dir` 补回，路径穿越校验 |
| `frontend/src/pages/LocalWorld.tsx` | **已修，已构建** | 相机按包围球取景，GLB 无材质时用顶点色 unlit，质量标签支持 `unreviewed` 等 |
| `docs/gta-reference-and-our-gap.md` | **已更新** | 证据边界修正，移除未证实的「规则拼房间」结论 |
| `tools/audit_glb.py` | **已写** | GLB 结构与顶点色统计，不做纹理覆盖率判断 |

---

## 4. A 机恢复 SSH 后的执行顺序

### 步骤 0：确认连通
```powershell
# A 机（唯一允许的 GPU 目标）
plink -batch -pw <密码> -hostkey SHA256:6sBj5Bm3V+zlayoAtgH2/LgsyfYSatpQt8i1W4TwX2Q -P 17348 root@ip.fz8.suanlix.cn "date"
```
当前实测端口连接成功，但服务端关闭 SSH 连接；不通就停，不再切换到 B。

### 步骤 1：检查磁盘（A 机根分区此前剩余约 5 GB）
先运行 `df -h /`、列出 `/opt/wm/data/jobs` 与 `/opt/wm/src`。只报告占用，不删除任何文件；
**删除前先列出清单给用户确认。**

### 步骤 2：确认 A 的工具链与数据
读取 `/opt/wm/data/real128/`、`/opt/wm/src/openMVS_gh/` 的状态和 OpenMVS 编译日志。
A 有 128 张 3072×2304 原图、COLMAP sparse 已注册 128/128；优先恢复 A 的 CPU OpenMVS。

### 步骤 3：同步脚本到 A
```powershell
pscp -P 17348 tools\consistency_gate.py tools\depth_warp_views.py tools\reprojection_check.py root@ip.fz8.suanlix.cn:/root/pipeline/
```
目标只能是 A；如果 SSH 仍关闭，停止上传，不要改连 B。

### 步骤 4：基线测量（不改任何数据）
```bash
bash /root/pipeline/remote_consistency_baseline.sh /opt/wm/data/real128/images
```
输出 `/root/coarse_*.json`。**这一步只做粗筛，不是几何验收**：
- 若现有视角的 pass_fraction 已经很高，说明问题不在生成，要重新查 OpenMVS 的参数。
- 若很低，继续步骤 5。

### 步骤 5：深度图
A 机上需要确认有哪些深度模型权重（`/opt/wm/weights` 下）。**本计划没有假设一定有某个深度模型**，
先列清单，选一个已存在的；没有则需要先下载，下载源只能用 `hf-mirror.com`。

### 步骤 6：深度投影
```bash
python /root/pipeline/depth_warp_views.py \
  --image /opt/wm/out/<job>/hero.png \
  --depth /opt/wm/out/<job>/depth.npy \
  --poses /opt/wm/out/<job>/poses.json \
  --out   /opt/wm/out/<job>/warp
```
`poses.json` 的格式见 `depth_warp_views.py` 文件头部。位姿需要和深度使用同一单位。

### 步骤 7：门禁（两级）

```bash
# 7a 粗筛：只回答「是不是同一个场景」，不通过就不必往下走
python /root/pipeline/consistency_gate.py --views /opt/wm/out/<job>/views --out /root/gate_coarse.json

# 7b 决定门禁：需要每视角图像 + 深度 .npy + poses.json
python /root/pipeline/reprojection_check.py --views /opt/wm/out/<job>/views_with_depth --out /root/gate_reprojection.json
```

**只有 7b 的 verdict 为 pass 才进入 OpenMVS。** 7a 通过不代表一致。

7b 的阈值 0.90 / 0.85 来自本地合成扫描（`docs/consistency-gate-calibration.md`），
在目标数据上要先跑一遍 `--views <已确认可用的视角集>` 拿到基线，再定数值，不要直接搬。

7b 依赖每视角深度。先列 A 机上 `/opt/wm/weights` 下已有的深度模型：
有则直接用；没有则需要下载，下载源只能用 `hf-mirror.com`，且**下载前先确认许可证**
（商用与非商用版本常常是不同权重，例如 Depth Anything V2 的 Small 与 Large）。

---

## 5. 验收标准

| 项目 | 标准 |
|---|---|
| 基线 | `remote_consistency_baseline.sh` 输出存在，并记录 pass_fraction |
| 深度投影 | 每个视角 `observed` 数值写入 report.json；空洞超过 0.6 的视角被标记 |
| 门禁 | 7b（深度重投影）在目标数据上重新校准过阈值，且 verdict 为 pass；7a 只作粗筛 |
| 下游 | 通过门禁后才运行 OpenMVS；OpenMVS 输出必须经过 `audit_glb.py` 检查 |
| 诚实性 | 页面和文档中明确标注哪些区域是观测、哪些是补全；不得用「内点率高」声称几何一致 |

---

## 6. 风险和未决问题

- **深度模型的选择**：相对深度的尺度需要额外对齐，否则位姿和深度不在同一单位。
- **空洞很大**：大角度视角的空洞可能超过一半，此时该视角应该丢弃，不应强行补全。
- **门禁指标的可信度**：相邻 NCC 与内点率已被证伪为一致性证据（见
  `docs/consistency-gate-calibration.md`）；重投影门禁的阈值来自合成数据，
  在目标数据上重新校准之前只能算「方法有效」，不算「数值可用」。
- **A 机磁盘**：上次记录根分区只剩约 5 GB，OpenMVS 稠密点云会很大；重连后先查看，清理前要用户确认。
- **网络不稳定**：所有远程步骤都要支持重试，并且是幂等的。
