# 服务器部署（47.238.180.93）

服务器目录 `/opt/scoil3-frontend`，一份 compose 管四个容器：

| 服务 | 作用 | 端口 |
|---|---|---|
| `frontend` | `frontend/Dockerfile`，nginx 托管 `vite build` 的产物 | 容器内 8080 |
| `backend` | `backend/Dockerfile`，FastAPI（`app.main`） | 容器内 8016 |
| `runner` | 同一镜像，`python -m app.runner`，把排队的任务派发到 GPU 主机 A | 无 |
| `nginx` | 对外 80；其余请求转给 `frontend`，`/api` 和 `/kits` 转给 `backend` | 80 |

- **数据**：宿主机 `/opt/scoil3-data`，挂载为 backend 和 runner 的 `/data`。里面是数据库 `jobs.sqlite`、`inputs`、`outputs`、`seva-views`、`generated-views`、`kits`、`local-worlds` 和 runner 的心跳文件。
- **配置**：`/opt/scoil3-frontend/deploy.env`，权限 600。内容来自本机的 `.env`，只把 `SF_PUBLIC_BASE_URL` 改成了 `http://47.238.180.93`。
- **`backend/Dockerfile` 和仓库根目录 Dockerfile 的差别**：
  - 不含前端，前端由 `frontend` 容器提供；
  - 多带了 `tools/seva/run_a.py`，runner 派发 24 视图任务时必须上传它；
  - 依赖从阿里云的 PyPI 镜像安装，这台服务器访问不到 pypi.org。

## 首次部署做了什么

1. 安装 Docker：用阿里云的 docker-ce 软件源，路径按 CentOS 8。
2. 本机执行 `cd frontend && npm run build`。产物在 `frontend/dist/`：`index.html`、每个路由的 `<route>.html`（预渲染标题/描述）、`assets/`、`models/`、`robots.txt`、`sitemap.xml`。把整个 `dist/` 放到服务器的 `/opt/scoil3-frontend/frontend/dist/`，连同 `compose.yaml`、`backend/`、`gateway/` 上传到服务器目录。
3. 把 `deploy.env` 上传到服务器目录。
4. 数据打包上传到 `/opt/scoil3-data/incoming/`，用 `sha256sum -c` 校验，解包到上一级，再执行 `chown -R 10001:10001 /opt/scoil3-data`。
5. `docker compose up -d --build`。

## 更新

```bash
cd /opt/scoil3-frontend

# 前端：本机重新构建后，把 frontend/dist/ 整个替换到服务器
# 例如：scp -r frontend/dist/* root@<server>:/opt/scoil3-frontend/frontend/dist/
docker compose up -d --build frontend

# 后端：替换 backend/ 下的代码后（runner 和后端用同一个镜像，两个都要重建）
docker compose up -d --build backend runner

# 改了 deploy.env 或 gateway/default.conf.template
docker compose up -d
```

部署后建议检查：

```bash
bash deploy.sh
curl -sI https://www.scoil2.com/pricing | grep -i cache-control   # 应为 no-cache
curl -sI https://www.scoil2.com/assets/ | grep -i cache-control   # assets 里的文件应为 immutable
curl -s -o /dev/null -w '%{http_code}\n' https://www.scoil2.com/not-a-real-page  # 应为 404
curl -sI http://scoil2.com/ | grep -i location                     # 应 301 到 https://www.scoil2.com/
curl -s https://www.scoil2.com/api/jobs | head                    # 不应出现 remote_workspace / client_id
```

## SEO 预渲染（2026-12）

- `cd frontend && npm run build` 会先构建客户端包，再执行 `vite build --ssr src/entry-server.tsx --outDir dist-ssr`，最后由 `scripts/prerender.mjs` 把每个公开路由渲染成真正的静态 HTML 写入 `dist/<route>.html`（首页为 `dist/index.html`，另有 `404.html`、`embed.html` 和 noindex 的登录/管理页）。
- 每个页面独立输出 title / description / canonical / OG / Twitter / robots，以及 Organization + WebSite + SoftwareApplication + WebPage + BreadcrumbList（`/pricing` 附加 FAQPage，`/quickstart` 附加 HowTo）JSON-LD；`dist/sitemap.xml` 由 `frontend/src/seo-data.json` 自动生成。
- 路由与文案元数据集中在 `frontend/src/seo-data.json`，客户端路由切换由 `frontend/src/seo.ts` 同步更新 head。修改页面文案或新增路由后请同步更新该文件。
- nginx（`deploy/server/frontend/nginx.conf`）对未知路径返回真实 404（`error_page 404 /404.html`），`/index.html`、`/pricing.html` 等 `.html` 请求 301 到干净 URL；旧入口 `/multi-view`、`/pixal.html` 等 301 到 `/generate`，`/local-world` 301 到 `/worlds`。
- 对外 canonical 主机是 `https://www.scoil2.com`；gateway 把 `scoil2.com`（含 HTTP）301 到 `https://www.scoil2.com`。
- IndexNow key 文件 `frontend/public/13a8975a75308e631583d75110d15eeb.txt` 随 dist 发布；内容更新后可向 `https://api.indexnow.org/indexnow` 推送 sitemap 中的 URL。

## 需要知道的

- **本机和服务器是两个独立实例**，各有各的 PostgreSQL 数据库（`jobs`/`orders`/`credit_*` 表）。在服务器上提交的任务由服务器的 runner 派发，两边共用 GPU 主机 A。
- **登录**：GitHub OAuth + 匿名浏览器标识；计费仍以浏览器 `X-SF-Client` 为主，服务端会按账号/客户端对账。
- **服务器在香港**（`cn-hongkong`）。从内地下载大文件很慢，部署时实测 30–45 KB/s。首页 hero 已改为 728 KB 的静态 GLB，不再依赖 74 MB 的任务产物。
- **只迁移了网站用到的数据。** `data/datasets`、`prompt-validation`、`benchmarks` 等开发数据没有上传。
