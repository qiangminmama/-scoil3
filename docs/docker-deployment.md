# Docker 部署

Docker Compose 2.24 或更新版本。镜像包含 FastAPI、构建后的 React 前端和 CPU 地图建模依赖。原有图像生成、OpenMVS 和 CAD 任务仍使用各自的远端服务配置。

```sh
docker compose up -d --build --wait
```

访问 `http://127.0.0.1:8016/#/map-3d`。默认端口仅绑定本机。服务器接入有认证与 HTTPS 的反向代理时，可以继续使用本机端口。宿主端口、绑定地址和镜像标签由 Compose 的 `SF_PORT`、`SF_BIND` 和 `SF_IMAGE` 配置。可选的 `deploy.env` 用于服务进程配置，例如 `SF_MAP_OVERPASS_URL` 和已有远端服务凭据。部署时在目标主机单独提供该文件。镜像构建上下文排除本地数据、凭据和模型输出。

## 生成和交付模型

在线模式使用 OpenStreetMap 和美国 USGS 3DEP。输入 WGS84 边界，每条边允许 100 米到 4 公里。也可以导入 OSM JSON/XML 和范围完全相同的 WGS84 Float32 USGS 高程 GeoTIFF。批量或正式交付使用缓存的源文件、自管 Overpass 或有服务协议的数据供应商。

可开启 USGS / USDA NAIP 正射影像，或导入与选区边界完全一致的 WGS84 RGB GeoTIFF。GLB 内嵌地表影像，ZIP 随附原始正射文件和数据归属。自备影像需具备相应使用权。

ZIP 内含 GLB、原始地图与 DEM、坐标与要素统计以及归属声明。发布模型时保留 OpenStreetMap 署名和适用的 ODbL 义务，显示 USGS 高程数据来源。GLB 为地图推导的简化几何，建筑缺少高度标签时使用估算。数据授权参考 [OSM 版权页](https://www.openstreetmap.org/copyright) 和 [USGS 数据使用条款](https://www.usgs.gov/faqs/what-are-terms-uselicensing-map-services-and-data-national-map)。

## 迁移到另一台主机

镜像和数据卷分别迁移。数据卷包含 GLB、源数据 ZIP、项目 SQLite 数据以及已安装的可选资产包。从源主机导出前先停止写入，以下以 Compose 默认镜像名为例。

```sh
docker compose stop app
docker image save scoil3:local -o scoil3-image.tar
docker compose run --rm --no-deps --user 0 -v "${PWD}:/transfer" app tar -C /data -czf /transfer/scoil3-data.tar.gz .
docker compose start app
```

将 `compose.yaml` 和两个 tar 文件传到目标主机，在目标目录执行。恢复到新的 Compose 数据卷，已有实例升级前单独备份其数据卷。

```sh
docker image load -i scoil3-image.tar
docker compose run --rm --no-deps --user 0 -v "${PWD}:/transfer:ro" app sh -c 'tar --no-same-owner -C /data -xzf /transfer/scoil3-data.tar.gz && chown -R 10001:10001 /data'
docker compose up -d --no-build --wait
```

跨 CPU 架构时，在目标架构重新构建镜像，数据卷备份可以直接恢复。常规重建镜像时保留 Compose 数据卷。
