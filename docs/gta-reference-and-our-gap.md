# 现状实测 vs. GTA 的世界构建方式

> 目的：用现在的浏览器实测结果回答两个问题——「我们现在到底做出了什么」，
> 以及「Rockstar 做 GTA 时是怎么做同一件事的」，据此决定这条链路还要不要继续。
> 结论先行：**整景一体化 MVS 不能作为主路线；可交付路线是资产级重建 + 规则化组合。**

---

## 1. 现在的效果（浏览器实测，2026-11-22 / 11-23）

两个 OpenMVS 资产都已经能在 `/worlds` 页面加载、拖拽、缩放。为此修了三个真实 bug：

| Bug | 现象 | 修复 |
|---|---|---|
| `app/local_world.py` 缺 `_world_dir` | 所有 `/files/*` 返回 500，图片/GLB 全裂 | 补回路径解析 + 目录穿越校验 |
| 预览相机直接使用 `world.json` 的归一化坐标 | 相机进到模型内部，只看到一小块 | 只取视角方向，按模型包围球自动取景并留构图偏移 |
| GLB 只有 `POSITION + COLOR_0`（无 NORMAL、无 material） | 有光照的材质渲染成全黑 | 预览层补算法线，无贴图时用 unlit 顶点色材质 |

### 1.1 红砖楼 · OpenMVS 精化（344,997 面 / 1,034,991 顶点 / 20.7 MB GLB）

`tools/audit_glb.py` 的硬指标：

```
POSITION 5126 VEC3  min [-0.652 -0.482 -0.696] max [0.552 0.241 0.969]
COLOR_0  5121 VEC4  mean [0.907 0.495 0.204 1.0]
orange-ish 81.1%
images 0  materials 0
```

- `COLOR_0` 有 81.1% 的顶点落在橙色区间；这是**顶点数占比**，不能直接当作表面积占比或纹理覆盖率。
- 当前预览 GLB 没有嵌入图片/材质，`world.json` 也说明它是从图集采样得到的顶点色版。
  橙色可能来自图集采样、UV 或无效区域等环节；检查原始 OBJ、MTL、UV 与纹理前，不能断言它是 OpenMVS 的兜底色。
- 浏览器里可见网格有游离碎片、主体呈薄片状；这是预览显示的质量问题，但封闭性和纹理覆盖仍需检查原始网格才能定量。

### 1.2 红砖楼 · OpenMVS 摄影测量（预览 117,158 面）

真实照片 128 张、稠密点云 197 MB、正式网格 317 万面 + 4096 纹理 13 MB。
但浏览器里是一层**黑白碎点/镂空剪影**——因为预览版被压到 25 万面顶点色、且丢掉了纹理。

> 说明：预览导出（`omvs_to_glb.py`）是顶点色代理，不含正式纹理，因此不能据此判断交付纹理质量。
> 两个浏览器 GLB 都没有嵌入贴图；真实纹理应检查 OpenMVS 的 OBJ/MTL/图集文件。

---

## 2. Rockstar 是怎么做的（2026 年公开访谈）

来源：Rob Nelson / Aaron Garbut 等人在 GTA VI 相关访谈、GTA V 环境美术师访谈与第三方图形分析。

1. **先实地研究，再确定取舍。** Rockstar 公开访谈提到到佛罗里达了解地点、社区和生活方式；
   航拍/随行等报道属于环境参考采集，不等于每栋资产都由摄影测量扫描。
2. **先白盒地图，再分区完成。** GTA V 环境美术师的公开描述提到先确定地标和道路/建筑白盒，
   验证整体布局后再逐区细化，并拆分地图以便并行制作。
3. **大世界靠细节层级和流式。** 第三方 GTA V 图形分析展示了多级细节与实时加载/卸载资产；
   这不代表 GTA VI 的每个内部实现都已公开。
4. **人工作者性与长期迭代很重要。** Rockstar 访谈强调对地点、房间用途和生活痕迹的设计，以及持续评估修正。

**证据边界：**「tag-based 自动拼房间」来自第三方 Corridor Crew 对预告片的解读，不是 Rockstar 对生产管线的正式确认；
本报告不把它当已证实做法。公开证据更支持「实地研究 + 白盒/分区 + 手工细化 + 迭代」。
GTA 也不是单纯的摄影测量项目，而是多年、多团队制作的游戏资产与引擎系统。

---

## 3. 差在哪（对照表）

| 维度 | GTA（Rockstar） | 我们现在 | 后果 |
|---|---|---|---|
| 世界从哪来 | 实地研究 + 手工制作与参考采集 | 生成图（无真视差）→ 一体 MVS | 合成视角不等于测量数据 |
| 组织方式 | 白盒地图、分区制作、资产系统与人工细化 | 单次 360° 一体网格 | 一处坏 = 全坏，不可复用 |
| 几何预算 | LOD 多级 + 流式 + 碰撞简化体 | 单层 100 万顶点 | 引擎里不可用 |
| 材质 | 烘焙 PBR + 贴花 + 视差细节 | 单张 4096 图集 | 近看糊、远看闪 |
| 验收 | 美术逐间过 + 性能门禁 | 只有顶点/面数 | 没法定「能用」 |
| 复用 | 一面墙/一扇窗用几千次 | 每个场景从零重建 | 成本随场景线性上涨 |

---

## 4. 三条硬结论

1. **「一张图/一句提示词 → 整景可漫游网格」目前没有通过质量验收。**
   预览代理显现出橙色顶点色、碎片和薄片状主体；这足以阻止我们称它为合格资产，
   但还不足以量化纹理覆盖率。继续投入前先检查原始网格和纹理，而非单纯加算力。
2. **可交付路线是「资产级重建 + 规则化组合」。**
   单体（石灯笼、亭子、建筑立面、一段桥）用多视图/真摄影测量出干净资产；
   场景由资产库 + 布局规则组装。我们之前砍掉的程序化 builder 并没有错，错在**资产是假的**。
3. **质量门槛必须可量化，并且写进 `world.json`。**
   建议第一版门禁：纹理覆盖率 ≥ 85%、单资产 LOD0 ≤ 5 万面、有独立碰撞体、水体/天空不进几何。

---

## 5. 下一步（按代价排序）

| 步骤 | 内容 | 验收 |
|---|---|---|
| S1（立刻） | 标注 GLB 是无贴图顶点色预览；检查原始 OBJ/MTL/UV/纹理，再按 UV 面积计算纹理覆盖率 | 不把顶点色占比冒充纹理覆盖率 |
| S2（半天） | 资产级跑通：石灯笼单体 21 帧 → OpenMVS → 纹理覆盖率/面数/封闭性 | 覆盖率 ≥85%，能作为 kit 件 |
| S3（1~2 天） | 资产库 + 现有 `scene` builder 组装 20m×20m 可漫游角落，出 GLB + 碰撞 | 浏览器里能走、能贴地 |
| S4（可选） | 远景背景用 3DGS（Marble 式），近景/碰撞用网格 | 帧率与观感同时达标 |

---

## 6. 参考

- The Guardian, [*A world of its own: inside the making of GTA VI*](https://www.theguardian.com/games/2026/nov/11/a-world-of-its-own-inside-the-making-of-the-most-detailed-grand-theft-auto-yet), 2026-11-11
- Bloomberg, [*Inside the Making of Grand Theft Auto 6*](https://www.bloomberg.com/features/2026-grand-theft-auto-6-making-of/), 2026-10-14
- Love Magazine, [*GTA VI: The American Dream*](https://lovemagazine.net/articles/gta-vi-the-american-dream)（Rob Nelson 访谈）, 2026-10-05
- BuzzFeed News, [*Building the World of Grand Theft Auto V*](https://www.buzzfeednews.com/article/josephbernstein/way-beyond-anything-weve-done-before-building-the-world-of-g), 2013-08-13
- Adrian Courrèges, [*GTA V - Graphics Study - Part 2*](https://www.adriancourreges.com/blog/2015/11/02/gta-v-graphics-study/)（第三方图形分析）, 2015-11-02
- Creative Bloq, *How Rockstar designed GTA 6's buildings…*, 2026-11-19
- SMBtech / Corridor Crew, *Why GTA 6's Graphics Are Revolutionary*, 2026-11-13
