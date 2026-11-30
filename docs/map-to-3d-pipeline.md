# 地图数据 → 可商用 3D 场景：能力与边界

目标：给一个经纬度范围（景区、街区、园区），输出**米制、可漫游、可进引擎**的 3D 场景，
并且每一部分都能说清「这是量出来的，还是推出来的」。

不使用任何生成式模型，不调用第三方生成 API。全部由公开地理数据 + 规则几何构成。

---

## 1. 流程

```
PBF（Geofabrik）──► tools/osm_extract_scenic.py ──► JSON（面/线/POI + 标签）
SRTM 1″（AWS）  ──► tools/dem_srtm.py           ──► 高程网格 .npz
                                   │
                                   ▼
                     tools/scenic_world.py  ──► mesh.glb + report.json + world.json
```

| 工具 | 输入 | 输出 |
|---|---|---|
| `osm_extract_scenic.py` | `.osm.pbf` + bbox | 多边形（水/林/草/公园/建筑）、线（各级道路、步道、墙、水系）、POI，含 `height` / `building:levels` / `name` 等标签；multipolygon 关系会拼成环并保留内环 |
| `dem_srtm.py` | bbox | 北向上的高程网格 + 经纬度参考，供场景采样 |
| `scenic_world.py` | 上面两者 | GLB（地形/水面/道路/建筑/树/围墙）+ 统计报告 + 可选的 `world.json` |

已实现的对象：

- **地形**：DEM 网格，顶点色按高程与坡度混合（低处草绿、高处岩灰、陡坡岩石）。
- **水面**：OSM 水体多边形，水位取自身岸线最低点下 0.25 m——不是猜的湖面高度。
- **道路**：按等级给宽度（高速 14 m → 步道 1.6 m），沿地形起伏铺设；主干路补虚线中心标线，城市道路补 1.4 m 人行道；桥梁标签可让桥面高于水位。
- **建筑**：OSM 轮廓拉伸；高度优先 `height`，其次 `building:levels × 3.2`，否则按建筑用途估值（公寓/酒店/办公楼/学校等用不同默认高度）并计入「推定」。平屋顶用途生成平顶，住宅等生成坡屋顶；标签 `roof:shape` 可指定屋顶型式。近景在贴图上叠加有限量的独立玻璃窗、窗框和入口几何，避免立面只是平面贴图。
- **树木**：仅在 OSM 标为林/草/公园/灌木的多边形内按网格抖动撒点，低模锥体，数量有上限。
- **POI**：景点/历史建筑/设施生成有限数量的彩色地图标记；名称和坐标另存 `poi_labels.json`，当前 GLB 不把文字做成立体字。
- **围墙/栅栏/绿篱**：`barrier` 线拉伸成薄墙。

---

## 2. 数据来源与许可（商用前提）

| 数据 | 来源 | 许可 | 商用 |
|---|---|---|---|
| 矢量（道路/建筑/水体/土地用途/POI） | OpenStreetMap，经 Geofabrik 分发 | **ODbL 1.0** | 可以，但必须署名「© OpenStreetMap contributors」，且**数据库衍生作品**需同样开放 |
| 高程 | SRTM 1″，经 AWS Open Data `elevation-tiles-prod` 分发 | 公开数据（NASA/USGS 衍生） | 可以，署名来源 |
| 树木/立面贴图 | 本项目程序生成 | 自有 | 可以 |

商用要点（不是法律意见，签合同前应让法务确认）：

1. **署名**：任何对外发布都要带 `© OpenStreetMap contributors`，`world.json` 的 `attribution` 字段已写入。
2. **ODbL 的边界**：渲染出的图片/视频/游戏内画面属于「Produced Work」，只需署名；但如果把**加工后的矢量数据库本身**对外提供，则触发 share-alike。只交付 GLB 通常没问题，批量交付「OSM 提取数据库」要单独评估。
3. **不要混入来源不明的底图**：卫星影像、商业地图切片不能直接贴到 OSM 提取出的几何上，那会引入第二个许可。
4. **精度声明**：SRTM 30 m 网格，地形高程误差约 ±10 m；建筑高度大量为推定值。合同里要写清，不能当测绘成果。

---

## 3. 什么是量的，什么是推的

| 内容 | 性质 | 说明 |
|---|---|---|
| 地形形状 | 量（30 m 网格） | SRTM，垂直精度约 ±10 m，局部陡坡会削平 |
| 水面位置 | 量 | OSM 岸线 |
| 水面高度 | 推 | 取岸线最低点下 0.25 m |
| 道路走向/等级/宽度 | 量 + 规则 | 走向与等级是 OSM，宽度按等级查表（不是实测路宽） |
| 建筑轮廓 | 量 | OSM 足迹 |
| 建筑高度 | 混合 | 有标签则量，否则按层数或默认 7 m，报告中给出推定比例 |
| 树种/树位 | 推 | 只在「是林地」的多边形内程序化摆放，不代表真实树种和株距 |
| 立面/材质 | 推 | 程序生成窗户贴图；不是实拍纹理 |
| POI 名称 | 量（OSM） | 只作为元数据/标注，不生成文字模型 |

---

## 4. 复现

```powershell
# 1. 抽取（需要 osmium）
python tools\osm_extract_scenic.py --pbf C:\AI\tmp\osm\china-latest.osm.pbf `
    --bbox 30.232 120.128 30.268 120.163 --out tools\samples\westlake.json

# 2. 高程
python tools\dem_srtm.py --bbox 30.232 120.128 30.268 120.163 --out out\dem\westlake.npz

# 3. 场景
python tools\scenic_world.py --osm tools\samples\westlake.json --dem out\dem\westlake.npz `
    --out out\westlake --name "西湖景区" --world-id westlake
```

生成的 `world.json` 放进 `data/local-worlds/<id>/` 后，`/worlds` 页面可直接打开。

---

## 5. 现状与缺口

- 建筑只有轮廓拉伸，没有坡屋顶、没有阳台、没有立面分件；窗户是平铺贴图。
- 树是锥体，没有树种差异；没有灌木、草丛、岩石。
- 水面是平面，没有波纹、没有岸线细节；没有桥（`bridge=yes` 未处理）。
- 没有路灯、长椅、指示牌等街道家具（OSM 里有，未提取）。
- 没有 LOD，也没有按瓦片切分；大于几平方公里的场景需要分块，否则三角面与显存会顶不住。
- 地形与建筑的接合没有做削坡/地基，坡地上建筑会有一侧悬空。
