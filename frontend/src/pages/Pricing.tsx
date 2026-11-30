import { useState } from "react";
import { Link, useSearchParams } from "react-router-dom";
import {
  ArrowRight,
  Check,
  CircleDollarSign,
  Clock,
  CreditCard,
  Minus,
  Receipt,
  Server,
  ShieldCheck,
} from "lucide-react";
import Nav from "../components/Nav";
import Footer from "../components/Footer";
import { PayModal } from "../components/PayModal";
import { Badge, Empty, Panel, PanelHead, Stat } from "../components/ui";
import { useBilling } from "../billing";
import type { Order } from "../api";

const INCLUDED = [
  "多视角图生成（提示词建场）",
  "COLMAP 相机校准 + OpenMVS 稠密重建",
  "网格 / 贴图 / GLB 导出与 3D 预览",
  "失败自动退回额度，重试不重复扣费",
];

const NOT_INCLUDED = [
  "跨任务长期 GPU 托管",
  "私有化部署与定制管线",
];

const STATUS_TEXT: Record<string, string> = {
  pending: "待支付",
  paid: "已支付",
  failed: "失败",
  expired: "已过期",
  canceled: "已取消",
};

function yuan(cents: number): string {
  return `¥${(cents / 100).toFixed(2)}`;
}

function timeOf(unix: number): string {
  const date = new Date(unix * 1000);
  return `${date.getMonth() + 1}/${date.getDate()} ${String(date.getHours()).padStart(2, "0")}:${String(
    date.getMinutes(),
  ).padStart(2, "0")}`;
}

export default function Pricing() {
  const { me } = useBilling();
  const [params] = useSearchParams();
  const [payOpen, setPayOpen] = useState(Boolean(params.get("order")));
  const [chosenPlan, setChosenPlan] = useState<string | null>(null);
  const initialOrder = params.get("order");

  const openBuy = (plan?: string) => {
    setChosenPlan(plan ?? null);
    setPayOpen(true);
  };

  return (
    <div className="min-h-screen bg-charcoal text-slate-200">
      <Nav />

      <header className="relative overflow-hidden border-b border-white/[.06]">
        <div className="pointer-events-none absolute inset-0 grid-bg" />
        <div
          className="pointer-events-none absolute inset-0"
          style={{
            background:
              "radial-gradient(45% 60% at 80% 0%, rgba(108,140,255,.16), transparent 65%), radial-gradient(35% 45% at 10% 10%, rgba(176,108,255,.1), transparent 65%)",
          }}
        />
        <div className="relative mx-auto max-w-6xl px-5 pb-10 pt-24 md:px-6">
          <p className="eyebrow mb-3">PRICING · PREPAID CREDITS</p>
          <h1 className="text-3xl font-black tracking-tight md:text-5xl">
            按次付费，<span className="hero-gradient-text">不订阅</span>
          </h1>
          <p className="mt-4 max-w-2xl text-sm leading-relaxed text-slate-400 md:text-[15px]">
            一次额度 = 一次完整建场：多视角图 → COLMAP 校准 → OpenMVS 稠密/网格/贴图 → GLB。
            生成失败会自动退回额度，重建重试不再扣费。
          </p>

          <div className="mt-6 flex flex-wrap items-center gap-3">
            {me?.enforce ? (
              <span className="inline-flex items-center gap-2 rounded-xl border border-white/10 bg-white/[.03] px-4 py-2.5 text-sm">
                <CircleDollarSign size={16} className="text-emerald-400" />
                剩余建场额度
                <span className="num text-lg font-semibold text-slate-100">{me.credits}</span>
                次
              </span>
            ) : (
              <Badge tone="amber">当前未开启额度校验（SF_BILLING_ENFORCE=0）</Badge>
            )}
            {me?.enforce && me.credits === 0 && (
              <span className="text-xs text-amber-300/90">额度已用完，购买后可继续生成与重建。</span>
            )}
            <button type="button" onClick={() => openBuy()} className="btn-primary">
              <CreditCard size={15} /> 购买额度
            </button>
          </div>
        </div>
      </header>

      <div className="mx-auto max-w-6xl px-5 py-8 md:px-6">
        <div className="grid gap-4 md:grid-cols-3">
          {(me?.plans ?? []).map((plan) => (
            <Panel
              key={plan.id}
              className={`relative overflow-hidden p-6 ${
                plan.highlight ? "border-accent/40 bg-accent/[.06]" : ""
              }`}
            >
              {plan.highlight && (
                <span className="absolute right-4 top-4 rounded-full bg-accent/20 px-2 py-0.5 text-[10px] text-indigo-200">
                  推荐
                </span>
              )}
              <div className="text-sm font-medium text-slate-200">{plan.name}</div>
              <div className="mt-3 flex items-baseline gap-1">
                <span className="text-4xl font-black text-slate-100">¥{plan.price}</span>
                <span className="text-xs text-slate-500">/ {plan.credits} 次</span>
              </div>
              <div className="mt-1 text-[11px] text-slate-500">约 ¥{plan.unit} / 次建场</div>
              <p className="mt-3 text-xs leading-relaxed text-slate-400">{plan.note}</p>
              <button
                type="button"
                onClick={() => openBuy(plan.id)}
                className={`mt-5 w-full ${plan.highlight ? "btn-primary" : "btn-ghost"}`}
              >
                购买 {plan.credits} 次 <ArrowRight size={14} />
              </button>
            </Panel>
          ))}
          {!me &&
            [0, 1, 2].map((index) => (
              <Panel key={index} className="h-64 animate-pulse bg-white/[.02]">
                <span className="sr-only">加载中</span>
              </Panel>
            ))}
        </div>

        <div className="mt-6 grid gap-4 lg:grid-cols-2">
          <Panel>
            <PanelHead title="额度包含什么" icon={<Check size={15} className="text-emerald-400" />} />
            <ul className="space-y-2.5 p-5 text-sm">
              {INCLUDED.map((item) => (
                <li key={item} className="flex items-start gap-2.5 text-slate-300">
                  <Check size={15} className="mt-0.5 shrink-0 text-emerald-400" />
                  {item}
                </li>
              ))}
              {NOT_INCLUDED.map((item) => (
                <li key={item} className="flex items-start gap-2.5 text-slate-600">
                  <Minus size={15} className="mt-0.5 shrink-0" />
                  {item}
                </li>
              ))}
            </ul>
          </Panel>

          <Panel>
            <PanelHead title="怎么计费" icon={<Receipt size={15} />} />
            <div className="space-y-3 p-5 text-xs leading-relaxed text-slate-400">
              <p>
                <span className="text-slate-200">扣费时机</span>：提交多视角图生成时扣 1 次；
                图生成失败会立刻退回。直接上传实拍照片重建时，在任务入队前扣 1 次。
              </p>
              <p>
                <span className="text-slate-200">不重复扣费</span>：同一批视角图重建第二次、失败重试、
                下载 GLB 与查看 3D 预览都不再扣额度。
              </p>
              <p>
                <span className="text-slate-200">支付安全</span>：支付宝异步通知与 Stripe Webhook
                都做签名校验、金额校验和幂等入账；订单与额度只存在你自己的数据库里。
              </p>
              <p className="flex items-center gap-1.5 text-slate-500">
                <Clock size={12} /> 未支付订单 30 分钟自动过期，过期后不占额度。
              </p>
            </div>
          </Panel>
        </div>

        {me && me.orders.length > 0 && (
          <Panel className="mt-6">
            <PanelHead
              title="我的订单"
              icon={<Receipt size={15} />}
              aside={<span className="num">{me.orders.length} 笔</span>}
            />
            <div className="divide-y divide-white/[.05]">
              {me.orders.map((order: Order) => (
                <div
                  key={order.id}
                  className="flex flex-wrap items-center gap-x-4 gap-y-1.5 px-5 py-3 text-xs"
                >
                  <span className="num text-slate-400">{order.id.slice(0, 12)}</span>
                  <span className="text-slate-500">{timeOf(order.created)}</span>
                  <span className="text-slate-300">{order.credits} 次</span>
                  <span className="num text-slate-300">{yuan(order.amount_cents)}</span>
                  <Badge
                    tone={
                      order.status === "paid"
                        ? "emerald"
                        : order.status === "pending"
                          ? "sky"
                          : "slate"
                    }
                  >
                    {STATUS_TEXT[order.status] ?? order.status}
                  </Badge>
                  {order.status === "pending" && (
                    <button
                      type="button"
                      className="btn-quiet ml-auto text-sky-300"
                      onClick={() => {
                        setChosenPlan(order.plan);
                        setPayOpen(true);
                      }}
                    >
                      继续支付
                    </button>
                  )}
                </div>
              ))}
            </div>
          </Panel>
        )}

        {me?.enforce && me.orders.length === 0 && (
          <div className="mt-6">
            <Empty>
              <div className="flex flex-col items-center gap-2">
                <Receipt size={22} className="text-slate-600" />
                <p>还没有订单。购买额度后，这里会显示支付状态和入账记录。</p>
              </div>
            </Empty>
          </div>
        )}

        <div className="mt-6 grid gap-4 sm:grid-cols-3">
          <Panel className="p-4">
            <Stat label="计费单位" value="1 次 / 建场" hint="生成 + 重建 + 导出" />
          </Panel>
          <Panel className="p-4">
            <Stat label="支付通道" value={
              me?.provider === "alipay" ? "支付宝" : me?.provider === "stripe" ? "Stripe" : "测试支付"
            } hint="自部署，订单落本地 SQLite" />
          </Panel>
          <Panel className="p-4">
            <Stat label="失败处理" value="自动退回" hint="幂等，不会重复扣费" />
          </Panel>
        </div>

        <div className="mt-8 flex items-start gap-3 rounded-xl border border-white/[.07] bg-white/[.02] p-5 text-xs leading-relaxed text-slate-400">
          <Server className="mt-0.5 shrink-0 text-accent" size={17} />
          <div>
            <span className="text-slate-200">也支持完全自托管。</span>{" "}
            整套 COLMAP + OpenMVS 管线、队列和前端都可以跑在你自己的 GPU 机器上，数据不出内网。
            本页的额度只对当前实例生效；私有化部署与源码授权请走
            <Link to="/quickstart" className="mx-1 text-accent hover:underline">
              部署指南
            </Link>
            里的联系入口。
          </div>
        </div>

        <div className="mt-8 flex items-center justify-center gap-2 text-[11px] text-slate-600">
          <ShieldCheck size={12} /> 支付回调验签 · 金额校验 · 幂等入账
        </div>
      </div>

      <PayModal
        open={payOpen}
        onClose={() => setPayOpen(false)}
        initialPlan={chosenPlan}
        initialOrderId={initialOrder}
      />
      <Footer />
    </div>
  );
}
