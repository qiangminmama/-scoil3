# 支付与建场额度

这套系统按「建场次数」预付费，不订阅。一次额度覆盖：

1. 多视角图生成（提示词建场），或直接上传实拍照片；
2. COLMAP 相机校准 + OpenMVS 稠密 / 网格 / 贴图；
3. GLB 导出与 3D 预览。

同一批视角图重复重建、失败重试、下载 GLB 都不再扣额度；图生成失败会自动退回。

## 数据模型

SQLite（`data/jobs.sqlite`）新增三张表：

| 表 | 作用 |
| --- | --- |
| `orders` | 订单：套餐、金额、支付通道、状态、二维码 / 收银台链接、过期时间 |
| `credit_ledger` | 额度流水：`+N` 入账、`-N` 扣费、`+N` 退款；`(client_id, reason, ref)` 唯一 |
| `credit_charges` | 扣费占位：一个 `ref`（批次或输入摘要）只扣一次 |

订单支付成功时，状态翻转与额度入账在同一个 SQLite 事务里完成；重复回调不会重复加额度。

## 身份

前端在 `localStorage["sf.client"]` 生成一个稳定 UUID，并通过 `X-SF-Client` 请求头传给后端。
**这不是登录认证**：它只用于单机自部署时区分浏览器。对外开放售卖前，请在反向代理或应用层加真正的账号体系，并把额度绑定到账号而不是这个头。

## 支付通道

`SF_PAYMENT_PROVIDER` 可选：

| 值 | 说明 |
| --- | --- |
| `auto`（默认） | 配了支付宝就用支付宝，否则配了 Stripe 就用 Stripe，都没有则 `unconfigured` |
| `alipay` | 支付宝开放平台，支持扫码（`precreate`）或电脑网站支付（`page`） |
| `stripe` | Stripe Checkout 托管收银台 + Webhook |

没有模拟支付通道：未配置凭据时通道是 `unconfigured`，`POST /api/orders` 返回
`503 payment_not_configured`，前端显示「支付通道正在开通中」，不会凭空发放额度。

### 支付宝

前置条件：支付宝开放平台创建应用，开通「当面付」或「电脑网站支付」，配置 RSA2 密钥。

```ini
SF_PAYMENT_PROVIDER=alipay
SF_ALIPAY_APP_ID=2026xxxxxxxxxxxx
SF_ALIPAY_APP_PRIVATE_KEY=应用私钥（PKCS8，PEM 或纯 base64 都可）
SF_ALIPAY_PUBLIC_KEY=支付宝公钥
SF_ALIPAY_SELLER_ID=可选，填写后会校验 seller_id
SF_ALIPAY_METHOD=precreate        # 扫码；或 page 跳转收银台
SF_ALIPAY_GATEWAY=https://openapi.alipay.com/gateway.do
SF_PUBLIC_BASE_URL=https://your.domain
```

- 异步通知地址：`https://your.domain/api/payments/alipay/notify`
- 同步返回地址（`page` 模式）：`https://your.domain/#/pricing?order=<订单号>`
- 回调会校验 RSA2 签名、`app_id`、订单号、金额和 `trade_status`，全部通过才入账。
- `precreate` 返回的二维码内容由前端用 `qrcode.react` 渲染，手机支付宝扫码即可。

### Stripe

```ini
SF_PAYMENT_PROVIDER=stripe
STRIPE_SECRET_KEY=sk_live_...
STRIPE_WEBHOOK_SECRET=whsec_...
SF_PUBLIC_BASE_URL=https://your.domain
SF_CURRENCY=CNY
```

Webhook 监听：

- `checkout.session.completed`
- `checkout.session.async_payment_succeeded`
- `checkout.session.expired`

地址：`https://your.domain/api/payments/stripe/webhook`
会校验 `Stripe-Signature`（HMAC-SHA256，默认 5 分钟容差）、`payment_status=paid` 与 `amount_total`。

本地联调：

```bash
stripe listen --forward-to http://127.0.0.1:8012/api/payments/stripe/webhook
```

## 套餐

定义在 `app/payments.py` 的 `PLANS`：

| id | 名称 | 额度 | 价格 |
| --- | --- | --- | --- |
| `starter` | 体验包 | 3 次 | ¥2.90 |
| `standard` | 标准包 | 12 次 | ¥9.90 |
| `studio` | 工作室包 | 40 次 | ¥29.90 |

改价只改这一处，前端从 `/api/billing/plans` 读取，不写死。

## 接口

| 方法 | 路径 | 说明 |
| --- | --- | --- |
| GET | `/api/billing/plans` | 套餐、通道、是否开启校验 |
| GET | `/api/billing/me` | 当前 client 的余额、流水、订单 |
| POST | `/api/orders` | `{"plan":"standard"}` 创建订单 |
| GET | `/api/orders/{id}` | 查询订单（仅本人 client） |
| POST | `/api/payments/alipay/notify` | 支付宝异步通知（form） |
| POST | `/api/payments/stripe/webhook` | Stripe Webhook（raw body + 签名） |

额度不足时业务接口返回 `402`，响应体带 `code=insufficient_credits` 和 `balance`，前端会直接弹出购买窗口。

## 关闭计费

```ini
SF_BILLING_ENFORCE=0
```

所有扣费变成 no-op，原有免费流程不受影响；定价页会显示「未开启额度校验」。

## 测试

```bash
python -m pytest tests/test_payments.py -q
```

覆盖：试用额度幂等、扣费 / 退款、订单重复回调、支付宝签名与金额校验、Stripe 签名与重复投递。

## 已知边界

- 没有账号系统，`X-SF-Client` 可被伪造；单机自部署可接受，多租户售卖前必须加登录。
- 退款目前是「失败自动退额度」；真实货币退款需要在支付宝 / Stripe 后台操作，系统不会自动原路退款。
- 支付宝响应报文未做公钥验签（仅依赖 TLS）；异步通知已验签。若要更严格，可补 `alipay_trade_precreate_response` 的原文验签。

## 任务扣费（服务端，2026-12 补齐）

- 所有提交接口现在都要求身份并扣额度：`/api/jobs`、`/api/reconstruction-jobs`、
  `/api/pixal-jobs`、`/api/pixal-mv-jobs`、`/api/pixal-auto-jobs`、
  `/api/generated-views/{batch}/reconstruct`。前端必须带 `X-SF-Client` 或已登录 Cookie，
  缺失返回 400。
- 扣费键 `job:<client_id>:<kind>:<digest>`：同一客户端对同一张输入只扣一次；
  换质量档位、失败重试都免费；已经完成过的输入再次提交直接复用结果、不再扣费。
- 任务失败（runner 判定）且该输入没有任何成功产物时自动退款；取消排队中的任务同样退款。
- 退款后再次提交会重新扣费（`credit_charges.refunded` 置回 0，流水每次一条）。
- 配置 `SF_ASSET_BASE` 后 runner 不再把 GLB 复制到香港，产物走算力主机直连下发，
  香港只保留 manifest / 日志 / 质检报告。
- 新增 `POST /api/orders/{order_id}/cancel`（仅 pending 可取消）；下单前自动清理过期订单。

### 接入真实支付

线上当前是支付宝真实通道（`SF_PAYMENT_PROVIDER=auto`，凭据齐全时自动选中 `alipay`）。
没有模拟支付兜底：凭据缺失时通道为 `unconfigured`，前端只提示开通中，不允许下单。

```ini
SF_PAYMENT_PROVIDER=alipay
SF_ALIPAY_APP_ID=...
SF_ALIPAY_APP_PRIVATE_KEY=...      # 应用私钥（PEM 或裸 base64 都行，也可以是文件路径）
SF_ALIPAY_PUBLIC_KEY=...           # 支付宝公钥
SF_ALIPAY_SELLER_ID=...            # 可选，校验收款方
SF_PUBLIC_BASE_URL=https://www.scoil2.com
```

异步通知地址是 `${SF_PUBLIC_BASE_URL}/api/payments/alipay/notify`，需是公网 HTTPS 可访问。

Stripe：`SF_PAYMENT_PROVIDER=stripe`、`STRIPE_SECRET_KEY`、`STRIPE_WEBHOOK_SECRET`，
webhook 指向 `/api/payments/stripe/webhook`。

## 开通支付宝：从 0 到 1

### 前置条件

- 营业执照（个体户可以；个人主体走「AI 网页应用收款」也能签网页支付）；
- 域名可从公网 HTTPS 访问（大陆服务器还需 ICP 备案；`www.scoil2.com` 已可用）；
- 支付宝商家账号，已完成实名。

### 步骤

1. `open.alipay.com` 登录 → 控制台 → 创建应用（网页应用）。
2. 产品中心 → 开通 **电脑网站支付**（`SF_ALIPAY_METHOD=page`）或 **当面付**（`precreate`，扫码更轻）。
3. 应用 → 开发设置 → 接口加签方式选「公钥」+ RSA2：
   - 用「支付宝密钥生成器」生成**应用私钥 / 应用公钥**；
   - 把应用公钥上传到开放平台；
   - 复制平台生成的**支付宝公钥**（不是应用公钥）。
4. 把三样东西交给我，或直接放到服务器 `/opt/scoil3-data/secrets/`：
   `alipay_app_key.pem`（应用私钥）、`alipay_public_key.pem`（支付宝公钥）。
5. 在服务器执行：

```bash
cd /opt/scoil3-frontend
bash enable-payment.sh alipay <APPID> <应用私钥文件> <支付宝公钥文件> [seller_id]
bash enable-payment.sh verify      # 下一单，确认返回 qr_code / pay_url
```

6. 扫码支付一笔最小金额，确认订单翻 `paid`、额度 +N。

### 不想等审核：沙箱联调

开放平台 → 开发工具 → **沙箱** 里能立刻拿到沙箱 APPID、沙箱密钥和沙箱买家账号：

```ini
SF_ALIPAY_GATEWAY=https://openapi-sandbox.dl.alipaydev.com/gateway.do
```

用沙箱版支付宝 App 扫码即可跑通下单 → 回调 → 入账，正式应用审核通过后只需换掉 APPID/密钥并删掉这行。

