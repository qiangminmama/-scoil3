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
2. 本机执行 `cd frontend && npm run build`，把 `dist/` 放进 `frontend/`，连同 `compose.yaml`、`backend/`、`gateway/` 上传到服务器目录。
3. 把 `deploy.env` 上传到服务器目录。
4. 数据打包上传到 `/opt/scoil3-data/incoming/`，用 `sha256sum -c` 校验，解包到上一级，再执行 `chown -R 10001:10001 /opt/scoil3-data`。
5. `docker compose up -d --build`。

## 更新

```bash
cd /opt/scoil3-frontend

# 前端：本机重新构建 dist 并替换 frontend/dist 后
docker compose up -d --build frontend

# 后端：替换 backend/ 下的代码后（runner 和后端用同一个镜像，两个都要重建）
docker compose up -d --build backend runner

# 改了 deploy.env
docker compose up -d
```

## 需要知道的

- **本机和服务器是两个独立实例**，各有各的 `jobs.sqlite`。在服务器上提交的任务由服务器的 runner 派发，两边共用 GPU 主机 A。
- **没有登录。** 计费靠匿名浏览器标识，`SF_ALLOW_MOCK_PAY=1` 时任何人都能给自己充值。
- **服务器在香港**（`cn-hongkong`）。从内地下载大文件很慢，部署时实测 30–45 KB/s，首页 74 MB 的示例模型要半小时左右才能加载完。
- **只迁移了网站用到的数据。** `data/datasets`、`prompt-validation`、`benchmarks` 等开发数据没有上传。
