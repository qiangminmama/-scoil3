# Scoil3 UE 资产质量验证方案

目标是可检查、可编辑、带材质的 UE 静态网格资产，不是只可渲染的 GS 场景。
当前 TripoSR 建筑样例质量失败，远程安装目录也不等于工具已验证可运行。

## 正式路线

单图只做概念预览；同一静态场景的多视图才进入摄影测量：

```text
输入检查 -> COLMAP 配准 -> 去畸变
-> OpenMVS 稠密点云 -> ReconstructMesh
-> RefineMesh -> TextureMesh
-> 网格修整/必要的重拓扑 -> GLB/FBX -> UE 验收
```

2DGS/3DGS 不进入 UE 网格交付链路。它们可用于视觉对比和新视角检查，
但不能代替 UE 所需的三角网格、UV、材质、LOD 和碰撞体。
Meshroom 只作为待验证替代方案，不能默认和 OpenMVS 串联。

## 关键规则

- 不能按图片数量直接授予 Production 等级，必须先检查重叠、视角覆盖、
  清晰度和相机配准结果。
- AI 补出的视角不能当作真实测量证据。
- 没有尺寸参照时必须标记 `scaleCalibrated=false`。
- 反射、透明、细杆、重复窗格和未拍摄部分单独标记低置信度。
- 不能只保留最大连通组件；栏杆、天线等真实细节可能是独立组件。
- 只修复确认属于缺陷的小孔，不封闭门窗等真实开口。
- execution 完成和质量审核通过必须是两个状态。

## 执行顺序

1. 核验远程二进制、版本、依赖、磁盘和 GPU，记录许可证。
2. 从当前 128 张图片中冻结一组具有有效重叠的实拍输入。
3. 配准并检查相机覆盖、重投影误差和断开的相机组。
4. 生成原始网格，检查正面、侧面、背面和线框；主体失败就停止后处理。
5. 保留原始版，再生成清理版，记录碎片处理规则和人工成本。
6. 修整 UV、法线、纹理接缝；结构失真时转人工或程序化结构建模。
7. 生成预览 GLB 和 UE 导入包，使用已知尺寸验证单位和轴向。
8. 在固定 UE 版本验收 Static Mesh、材质、尺度、轴心、碰撞和性能。

## 验收状态

`unreviewed`、`needs_review`、`rejected`、`accepted`。

当前先交付一个候选建筑的原始网格、清理网格、纹理、几何报告、
失败记录和 UE 实测结果，再决定扩大样本。当前 TripoSR 结果不能标记为 accepted。

参考：

- https://colmap.github.io/tutorial.html
- https://github.com/cdcseacave/openMVS
- https://registry.khronos.org/glTF/specs/2.0/glTF-2.0.html
