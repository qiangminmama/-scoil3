# 一致性门禁校准记录（本地，2026-11-24）

> 结论先行：**原有的「相邻视角 NCC + ORB/RANSAC 内点率」不能当作一致性门禁。**
> 在可控实验里，把一栋 1.2 m 宽的建筑在两个视角之间挪动 1 m，内点率从 0.91 变成 0.96（更高了），
> 相邻视角 NCC 只从 0.988 掉到 0.805，而同样这组图的**深度重投影**一致性从 0.994 掉到 0.069。
> 因此门禁改成两级：`consistency_gate.py` 只做「是不是同一个场景」的粗筛，
> `reprojection_check.py` 才是决定能不能进 OpenMVS 的那一道。

本文所有数字都可用文末命令复现，全部在本机 CPU 上完成，没有用远程机器、没有用任何在线 API。

---

## 1. 测了什么

| 数据集 | 来源 | 用途 |
|---|---|---|
| Gerrard Hall 真实照片 76 张 | 本地 `data/datasets/gerrard-hall.zip`（下载被截断，用 `tools/recover_zip_images.py` 从 local header 恢复出 76 张 JPEG） | 真实多视角「好样本」的分布 |
| SV3D-p 6 视角环 | 本地 `data/local-worlds/a-foggy-pine-forest-at-d-cf4872f2/view_0*.png`（az 30/90/…/330） | 生成式多视角「坏样本」的分布 |
| 合成场景（真值已知） | `tools/synthetic_gate_experiment.py` 里的 z-buffer 光栅化器：地面 + 3 个盒子，384×384，FOV 60° | 精确控制「漂移量」，测两种指标的灵敏度 |

合成场景里的「漂移」定义：第三个盒子（1.2 m × 3.1 m × 1.2 m）相对其他几何整体平移 `d` 米。
这正是生成式多视角出问题的方式——同一个物体在不同视角里位置/形状不一致。

---

## 2. 灵敏度：同一个场景，只改漂移量

相机 A 在 az=0°，相机 B 在 az=4°，两者绕同一目标；只有盒子的位置按 `d` 变化。

| 漂移 d | 相邻视角 NCC | ORB/RANSAC 内点率 | 深度重投影 NCC | 重投影 MAE |
|---|---|---|---|---|
| 0（真值） | 0.988 | 0.907 | **0.994** | 0.001 |
| 0.02 m | 0.989 | 0.933 | 0.992 | 0.001 |
| 0.05 m | 0.986 | 0.911 | 0.969 | 0.002 |
| 0.10 m | 0.978 | 0.906 | 0.929 | 0.004 |
| 0.20 m | 0.961 | 0.941 | 0.850 | 0.007 |
| 0.40 m | 0.925 | 0.940 | 0.625 | 0.015 |
| 1.00 m | 0.805 | 0.956 | 0.069 | 0.039 |

- 相邻视角 NCC 掉 0.05 需要 **0.4 m** 漂移。
- 内点率在整个范围内**没有下降**（0.907 → 0.956）。它衡量的是「两边还能不能找到相同的特征点」，
  而 RANSAC 的 F/H 模型可以把整体位移吸收掉，所以它对「物体挪位置」几乎不敏感。
- 重投影 NCC 掉 0.05 只需要 **0.1 m** 漂移，灵敏度高约 4 倍；1 m 漂移时已接近完全不相关（0.069）。

这条结论比数字本身更重要：**内点率不能用来证明几何一致。**

### 2.1 真实照片上的对照

对真实照片对（Gerrard `IMG_2331`/`IMG_2332`，512 px）做同样的平滑形变扫描
（`tools/gate_sensitivity.py`，幅度 0→16 px）：相邻 NCC 从 0.621 **升到** 0.642，
内点率在 0.22–0.28 的噪声带内不动。

原因：真实拍摄的两张照片在 512 px 上并不是像素级对齐的（手持位姿差就是几十像素），
所以相邻 NCC 反映的是「明暗大结构像不像」，不是「几何对不对」。
这与第 2 节的合成结果一致——**相邻 NCC 只能做粗筛**。

---

## 3. 端到端夹具：干净 / 0.1 m 漂移 / 0.4 m 漂移

用 `tools/make_synthetic_views.py` 写出 6 个视角（每 4°，含 PNG + 深度 `.npy` + `poses.json`），
漂移从第 4 个视角开始出现，即只有 `view_02 ↔ view_03` 这一对跨越漂移边界。

| 夹具 | 跨边界那对的相邻 NCC | 跨边界那对的内点率 | 跨边界那对的重投影 NCC | 相邻门禁判定 | 重投影门禁判定 |
|---|---|---|---|---|---|
| clean | 0.9915 | 0.8615 | 0.9915 | pass | **pass** |
| drift 0.1 m | 0.9757 | 0.8286 | 0.8654 | pass | **warn** |
| drift 0.4 m | 0.9218 | 0.8400 | 0.4972 | pass | **fail** |

- 相邻门禁（阈值 0.25/0.25，默认值）在三种情况下全部 pass。不是阈值调得松的问题：
  干净样本本身最低到 0.947，而与 0.4 m 漂移的 0.922 只差 0.025，**动态范围重叠，不存在可用阈值**。
- 重投影门禁的三种情况分离干净，且只报出真正越界的那一对。

这也暴露了原实现的一个设计错误：只看中位数会把「只有一次跳变」的漂移平均掉。
现在的判定是 `任一pair fail → 整体 fail`，因为登记阶段错一对就会断链。

---

## 4. 真实照片与生成式环的分布（粗筛指标）

`tools/consistency_gate.py --calibrate`，工作分辨率 512 px，中心裁剪 384 px。

| 数据集 | 采样 | NCC 中位数 | NCC p05 | 内点率中位数 | 内点率 p05 |
|---|---|---|---|---|---|
| Gerrard Hall 真实照片 | stride 1（相邻） | 0.564 | 0.094 | 0.639 | 0.094 |
| Gerrard Hall 真实照片 | stride 3 | 0.292 | −0.013 | 0.205 | 0.035 |
| Gerrard Hall 真实照片 | stride 6 | 0.239 | −0.062 | 0.046 | 0.032 |
| SV3D-p 6 视角环 | 60° 间隔 | 0.134 | 0.105 | 0.047 | 0.042 |

读法：
- 小基线（stride 1）下真实照片明显高于 SV3D 环，但这**混杂了基线大小**：stride 6 的真实照片
  在 NCC 上已经接近 SV3D 环，内点率甚至更低。
- 所以「真实 vs 生成」的差距并不能单靠这组指标说明；SV3D 环真正的问题在 60° 的大基线，
  而补拍同样大基线的真实照片并不存在，无法直接对照。
- 结论：这两个指标只能做粗筛，不能区分「大基线但一致」和「漂移」。

补充证据边界：Gerrard 的 76 张是真实拍摄，但其中有若干相邻对本身就不重叠（NCC 低到 0.04），
说明拍摄路径里有大幅转向。这些对在任何门禁下都会失败，这是数据属性，不是门禁缺陷。
另外 `data/datasets/gerrard-hall.zip` 是**不完整下载**（缺中央目录、尾部缺失），
恢复出的 76 张可用，但该数据集不算完整样本。

---

## 5. 现在的门禁设计

```
远处/生成的多视角图
      │
      ├─ consistency_gate.py        ← 粗筛，只回答「是不是同一个场景」
      │      NCC ≥ 0.25 且 内点率 ≥ 0.25（默认值，未校准）
      │      失败 → 直接停，不值得继续
      │
      └─ reprojection_check.py      ← 决定门禁，需要 每视角图像 + 深度 + 位姿
             median 不参与判定；任一相邻 pair 不过 → fail
             pass ≥ 0.90 / warn 0.85–0.90 / fail < 0.85
```

阈值 0.90 / 0.85 来自第 2 节的合成扫描（0 漂移 = 0.994，0.1 m = 0.929，0.4 m = 0.625），
**只在合成数据上成立，还没有在生成数据上跑过**。报告里写了
`"calibrated_on_generated_data": false`，不许当成已验证结论对外用。

已知限制（必须写清楚，否则会被误用）：
1. 重投影门禁需要每个视角的深度图。SV3D 只输出 RGB，没有深度，所以真实链路还缺这一步。
   本地没有可用的单目深度权重；候选模型（Depth Anything V2 等）的许可证尚未在本会话核对，
   Small 版本对外宣称 Apache-2.0，其余版本可能是 CC-BY-NC，商用前必须逐个确认。
2. 阈值来自一个合成场景（一个盒子、一种材质、384×384）。场景复杂度、纹理、光照都会改变基线值，
   所以正式使用前要在**目标数据集**上重跑一遍扫描，取同一套流程的数值。
3. 遮蔽/新暴露区域会出现空洞，本工具只在观测到的像素上打分，因此覆盖率高估了可用性；
   报告里的 `coverage` 要一起看。

---

## 6. 复现命令

```powershell
# 恢复被截断 zip 里的真实照片（76 张）
python tools\recover_zip_images.py --zip data\datasets\gerrard-hall.zip --out C:\AI\tmp\gerrard\images

# 灵敏度扫描（真值已知）
python tools\synthetic_gate_experiment.py --out C:\AI\tmp\gerrard\synthetic_gate.json

# 夹具 + 两个门禁
python tools\make_synthetic_views.py --out C:\AI\tmp\syn\clean  --views 6 --drift-m 0
python tools\make_synthetic_views.py --out C:\AI\tmp\syn\drift40 --views 6 --drift-m 0.4 --drift-view 3
python tools\reprojection_check.py --views C:\AI\tmp\syn\drift40 --out C:\AI\tmp\syn\drift40_report.json
python tools\consistency_gate.py   --views C:\AI\tmp\syn\drift40 --glob "view_*.png"

# 真实照片与生成式环的分布
python tools\consistency_gate.py --views C:\AI\tmp\gerrard\images --calibrate --out gate_stride1.json
python tools\consistency_gate.py --views C:\AI\tmp\gerrard\images --stride 6 --calibrate --out gate_stride6.json
python tools\consistency_gate.py --views data\local-worlds\a-foggy-pine-forest-at-d-cf4872f2 --glob "view_*.png" --calibrate

# 真实照片上的负对照（形变不改变分数）
python tools\gate_sensitivity.py --a C:\AI\tmp\gerrard\images\IMG_2331.JPG --b C:\AI\tmp\gerrard\images\IMG_2332.JPG

# 回归测试：粗筛放过 0.4 m 漂移，重投影门禁拦住
python tools\test_gate_separation.py
```

运行环境：`C:\AI\tmp\osmenv\Scripts\python.exe`，需要 `numpy`、`pillow`、`opencv-python-headless`、`scipy`。

---

## 7. 还没做的事（不要当成已经做完）

- **重投影门禁没有在真实生成数据上跑过**：需要 SV3D 的每视角深度或远程照片深度。远程任务目标已切换为 A；A SSH 恢复前无法执行，B 已停用。
- **阈值需要在目标数据上重新扫描**：合成扫描只证明方法有效，不证明数值可直接搬运。
- **没有验证门禁与下游质量的相关性**：还没证明「重投影 pass 的视角集」做出来的 OpenMVS 网格更好。
  这需要远程 GPU 恢复后，对同一批视角做 A/B（门禁 pass 组 vs 全量组），比较网格质量。
- **单目深度的许可证**：未核对，商用前必须确认。
