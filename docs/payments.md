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
| `auto`（默认） | 配了支付宝就用支付宝，否则配了 Stripe 就用 Stripe，都没有则 `mock` |
| `mock` | 测试通道，前端点「模拟支付」直接入账，不产生真实扣款 |
| `alipay` | 支付宝开放平台，支持扫码（`precreate`）或电脑网站支付（`page`） |
| `stripe` | Stripe Checkout 托管收银台 + Webhook |

### 本地 / 演示：mock

`.env`：

```ini
SF_PAYMENT_PROVIDER=mock
SF_BILLING_ENFORCE=1
SF_TRIAL_CREDITS=1
SF_ALLOW_MOCK_PAY=1
SF_PUBLIC_BASE_URL=http://127.0.0.1:8012
```

打开 `/#/pricing` → 选套餐 → 去支付 → 「模拟支付」。额度立即到账。
生产环境把 `SF_ALLOW_MOCK_PAY=0`，并切到真实通道。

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
| `starter` | 体验包 | 3 次 | ¥29 |
| `standard` | 标准包 | 12 次 | ¥99 |
| `studio` | 工作室包 | 40 次 | ¥299 |

改价只改这一处，前端从 `/api/billing/plans` 读取，不写死。

## 接口

| 方法 | 路径 | 说明 |
| --- | --- | --- |
| GET | `/api/billing/plans` | 套餐、通道、是否开启校验 |
| GET | `/api/billing/me` | 当前 client 的余额、流水、订单 |
| POST | `/api/orders` | `{"plan":"standard"}` 创建订单 |
| GET | `/api/orders/{id}` | 查询订单（仅本人 client） |
| POST | `/api/orders/{id}/mock-pay` | 仅 mock 通道可用 |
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
- `mock` 通道只用于演示，务必在生产环境关闭。
