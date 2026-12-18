import { useEffect, useState } from "react";
import { Link, useSearchParams } from "react-router-dom";
import {
  ArrowRight,
  Check,
  ChevronDown,
  Clock,
  Coins,
  CreditCard,
  Minus,
  Receipt,
  Server,
  ShieldCheck,
  Sparkles,
  Wallet,
} from "lucide-react";
import Nav from "../components/Nav";
import Footer from "../components/Footer";
import { PayModal } from "../components/PayModal";
import { Badge, Empty, Panel, PanelHead } from "../components/ui";
import { useBilling } from "../billing";
import { authChanged, useAuth } from "../auth";
import type { BillingPlan, Order } from "../api";
import FAQ from "../faq.json";
import DEFAULT_PLANS from "../plans.json";

const AUTH_NOTICE: Record<string, string> = {
  ok: "GitHub 登录成功。",
  denied: "你取消了 GitHub 授权。",
  failed: "GitHub 登录失败或已过期，请重试。",
};

// What every credit buys. The same for every plan: plans only change the price per credit.
const INCLUDED = [
  "单图 / 多视图生成 3D 模型（Pixal3D）",
  "4K/8K PBR 贴图 + 原图重投影",
  "网格 / 贴图 / GLB 导出与 3D 预览",
  "失败自动退回额度，重试不重复扣费",
];

const NOT_INCLUDED = ["跨任务长期 GPU 托管", "私有化部署与定制管线"];

function yuan(cents: number): string {
  return `¥${(cents / 100).toFixed(2)}`;
}

function timeOf(unix: number): string {
  const date = new Date(unix * 1000);
  return `${date.getMonth() + 1}/${date.getDate()} ${String(date.getHours()).padStart(2, "0")}:${String(
    date.getMinutes(),
  ).padStart(2, "0")}`;
}

const STATUS_TEXT: Record<string, string> = {
  pending: "待支付",
  paid: "已支付",
  failed: "失败",
  expired: "已过期",
  canceled: "已取消",
};

function PlanCard({ plan, onBuy }: { plan: BillingPlan; onBuy: (id: string) => void }) {
  return (
    <div
      className={`relative flex flex-col rounded-2xl border p-6 shadow-2xl backdrop-blur-2xl transition ${
        plan.highlight
          ? "border-accent/45 bg-accent/[.10] shadow-[inset_0_1px_0_rgba(255,255,255,.16),0_28px_70px_-32px_rgba(108,140,255,.65)]"
          : "border-white/[.10] bg-white/[.035] hover:border-white/25 hover:bg-white/[.055]"
      }`}
    >
      {plan.highlight && (
        <span className="absolute -top-3 left-6 inline-flex items-center gap-1 rounded-full accent-gradient px-3 py-0.5 text-[11px] font-semibold text-white">
          <Sparkles size={11} /> 推荐
        </span>
      )}
      <div className="text-sm font-medium text-slate-300">{plan.name}</div>
      <div className="mt-4 flex items-baseline gap-2">
        <span className="num text-4xl font-black text-slate-50">¥{plan.price}</span>
        <span className="text-xs text-slate-400">一次性</span>
      </div>
      <div className="mt-2 flex items-center gap-1.5 text-xs text-slate-400">
        <Coins size={13} className="text-emerald-400" />
        <span className="num text-slate-200">{plan.credits}</span> 次建场额度
      </div>
      <div className="num mt-1 text-[11px] text-slate-400">约 ¥{plan.unit} / 次</div>
      <p className="mt-4 min-h-[2.5rem] text-xs leading-relaxed text-slate-400">{plan.note}</p>
      <button
        type="button"
        onClick={() => onBuy(plan.id)}
        className={`mt-6 w-full ${plan.highlight ? "btn-primary" : "btn-ghost"}`}
      >
        购买 {plan.credits} 次 <ArrowRight size={14} />
      </button>
    </div>
  );
}

function FaqItem({ q, a }: { q: string; a: string }) {
  return (
    <details className="group border-b border-white/[.06] py-4 last:border-0">
      <summary className="flex cursor-pointer list-none items-center justify-between gap-4 text-sm text-slate-200">
        {q}
        <ChevronDown size={16} className="shrink-0 text-slate-400 transition group-open:rotate-180" />
      </summary>
      <p className="mt-3 text-xs leading-relaxed text-slate-400">{a}</p>
    </details>
  );
}

export default function Pricing() {
  const { me } = useBilling();
  const { user } = useAuth();
  const [params] = useSearchParams();
  const [payOpen, setPayOpen] = useState(Boolean(params.get("order")));
  const [chosenPlan, setChosenPlan] = useState<string | null>(null);
  const initialOrder = params.get("order");
  const authResult = params.get("auth");
  const [notice, setNotice] = useState<string | null>(null);

  useEffect(() => {
    if (!authResult || !(authResult in AUTH_NOTICE)) return;
    setNotice(AUTH_NOTICE[authResult]);
    if (authResult === "ok") authChanged();
  }, [authResult]);

  const openBuy = (plan?: string) => {
    setChosenPlan(plan ?? null);
    setPayOpen(true);
  };

  // Render the current public plans immediately (including during SSR/prerender);
  // the live API response replaces them once billing info arrives.
  const plans: BillingPlan[] = me?.plans?.length ? me.plans : DEFAULT_PLANS;
  const providerLabel =
    me?.provider === "alipay" ? "支付宝" : me?.provider === "stripe" ? "Stripe" : "未开通";

  return (
    <div className="min-h-screen page-bg text-slate-200">
      <Nav />
      <main id="main">
      {notice && (
        <div className="fixed inset-x-0 top-14 z-30 flex justify-center px-4">
          <div
            role="status"
            className="glass flex items-center gap-3 px-4 py-2 text-sm text-slate-200"
          >
            {notice}
            <button type="button" onClick={() => setNotice(null)} className="text-slate-400 hover:text-slate-200">
              关闭
            </button>
          </div>
        </div>
      )}

      {/* Hero */}
      <header className="relative overflow-hidden border-b border-white/[.06]">
        <div className="pointer-events-none absolute inset-0 grid-bg" />
        <div
          className="pointer-events-none absolute inset-0"
          style={{
            background:
              "radial-gradient(45% 60% at 80% 0%, rgba(108,140,255,.16), transparent 65%), radial-gradient(35% 45% at 10% 10%, rgba(176,108,255,.1), transparent 65%)",
          }}
        />
        <div className="relative mx-auto max-w-6xl px-5 pb-14 pt-24 md:px-6">
          <div className="grid items-end gap-8 lg:grid-cols-[1fr_auto]">
            <div>
              <p className="eyebrow mb-3">PRICING · PREPAID CREDITS</p>
              <h1 className="text-3xl font-black tracking-tight md:text-5xl">
                充值额度，<span className="hero-gradient-text">按次生成</span>
              </h1>
              <p className="mt-4 max-w-2xl text-sm leading-relaxed text-slate-400 md:text-[15px]">
                不订阅、不绑定月费。一次额度 = 一次完整建场，失败自动退回，用多少付多少。
              </p>
              {!user && (
                <div className="mt-6 flex flex-wrap items-center gap-3">
                  <Link to="/signup" className="btn-primary">
                    免费注册 <ArrowRight size={14} />
                  </Link>
                  <span className="text-xs text-slate-400">注册后即可购买额度并保存订单</span>
                </div>
              )}
            </div>

            {/* Balance card */}
            <div className="glass w-full min-w-[260px] p-5 lg:w-[300px]">
              <div className="flex items-center justify-between text-[11px] uppercase tracking-wider text-slate-400">
                <span className="flex items-center gap-1.5">
                  <Wallet size={12} /> 我的额度
                </span>
                <span>{providerLabel}</span>
              </div>
              {me?.enforce ? (
                <>
                  <div className="mt-3 flex items-baseline gap-2">
                    <span className="num text-4xl font-black text-slate-50">{me.credits}</span>
                    <span className="text-sm text-slate-400">次可用</span>
                  </div>
                  {me.credits === 0 && (
                    <p className="mt-2 text-xs text-amber-300/90">额度已用完，购买后可继续生成与重建。</p>
                  )}
                </>
              ) : (
                <div className="mt-3">
                  <Badge tone="amber">当前未开启额度校验</Badge>
                  <p className="mt-2 text-[11px] text-slate-400">SF_BILLING_ENFORCE=0，生成不扣费。</p>
                </div>
              )}
              <button type="button" onClick={() => openBuy()} className="btn-primary mt-5 w-full">
                <CreditCard size={15} /> 立即充值
              </button>
            </div>
          </div>
        </div>
      </header>

      <div className="mx-auto max-w-6xl px-5 py-12 md:px-6">
        {/* Plans */}
        <section aria-labelledby="plans-title">
          <div className="mb-6 flex flex-wrap items-end justify-between gap-3">
            <div>
              <p id="plans-title" className="text-xl font-semibold text-slate-100">
                选择充值套餐
              </p>
              <p className="mt-1 text-xs text-slate-400">充值越多，单次建场成本越低。</p>
              <p className="mt-3 max-w-2xl text-sm leading-relaxed text-slate-300">
                价格速览：体验包 <b className="text-slate-100">¥2.90</b>（3 次，约 ¥0.97/次）、标准包{" "}
                <b className="text-slate-100">¥9.90</b>（12 次，约 ¥0.82/次）、工作室包{" "}
                <b className="text-slate-100">¥29.90</b>（40 次，约 ¥0.75/次）。按次计费不订阅，支付宝在线支付，生成失败自动退回额度。
              </p>
            </div>
          </div>

          <div className="grid gap-5 pt-3 md:grid-cols-3">
            {plans.map((plan) => (
              <PlanCard key={plan.id} plan={plan} onBuy={(id) => openBuy(id)} />
            ))}
          </div>
        </section>

        {/* Comparison */}
        {plans.length > 0 && (
          <section className="mt-16" aria-labelledby="compare-title">
            <h2 id="compare-title" className="mb-5 text-xl font-semibold text-slate-100">
              套餐对比
            </h2>
            <div className="overflow-x-auto rounded-2xl border border-white/[.07]">
              <table className="w-full min-w-[480px] text-left text-sm">
                <thead className="bg-white/[.03] text-xs text-slate-400">
                  <tr>
                    <th className="px-5 py-3 font-medium">项目</th>
                    {plans.map((plan) => (
                      <th key={plan.id} className="px-5 py-3 font-medium text-slate-200">
                        {plan.name}
                        {plan.highlight && <span className="ml-2 text-[10px] text-indigo-300">推荐</span>}
                      </th>
                    ))}
                  </tr>
                </thead>
                <tbody className="divide-y divide-white/[.05]">
                  <tr>
                    <td className="px-5 py-3 text-slate-400">支付金额</td>
                    {plans.map((plan) => (
                      <td key={plan.id} className="num px-5 py-3 text-slate-200">
                        ¥{plan.price}
                      </td>
                    ))}
                  </tr>
                  <tr>
                    <td className="px-5 py-3 text-slate-400">建场额度</td>
                    {plans.map((plan) => (
                      <td key={plan.id} className="num px-5 py-3 text-slate-200">
                        {plan.credits} 次
                      </td>
                    ))}
                  </tr>
                  <tr>
                    <td className="px-5 py-3 text-slate-400">单次成本</td>
                    {plans.map((plan) => (
                      <td key={plan.id} className="num px-5 py-3 text-slate-200">
                        ¥{plan.unit}
                      </td>
                    ))}
                  </tr>
                  {INCLUDED.map((item) => (
                    <tr key={item}>
                      <td className="px-5 py-3 text-slate-400">{item}</td>
                      {plans.map((plan) => (
                        <td key={plan.id} className="px-5 py-3">
                          <Check size={15} className="text-emerald-400" />
                        </td>
                      ))}
                    </tr>
                  ))}
                  {NOT_INCLUDED.map((item) => (
                    <tr key={item}>
                      <td className="px-5 py-3 text-slate-400">{item}</td>
                      {plans.map((plan) => (
                        <td key={plan.id} className="px-5 py-3">
                          <Minus size={15} className="text-slate-400" />
                        </td>
                      ))}
                    </tr>
                  ))}
                </tbody>
              </table>
            </div>
          </section>
        )}

        {/* Billing rules + payment */}
        <div className="mt-16 grid gap-4 lg:grid-cols-2">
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
                <li key={item} className="flex items-start gap-2.5 text-slate-400">
                  <Minus size={15} className="mt-0.5 shrink-0" />
                  {item}
                </li>
              ))}
            </ul>
          </Panel>

          <Panel>
            <PanelHead title="支付与安全" icon={<ShieldCheck size={15} />} />
            <div className="space-y-3 p-5 text-xs leading-relaxed text-slate-400">
              <p>
                <span className="text-slate-200">支付通道</span>：{providerLabel}。支付宝异步通知与 Stripe Webhook
                都做签名校验、金额校验和幂等入账。
              </p>
              <p>
                <span className="text-slate-200">数据归属</span>：订单与额度只存在你自己的数据库里，不经过第三方
                账户体系。
              </p>
              <p className="flex items-center gap-1.5 text-slate-400">
                <Clock size={12} /> 未支付订单 30 分钟自动过期，过期后不占额度。
              </p>
            </div>
          </Panel>
        </div>

        {/* Orders */}
        {me && me.orders.length > 0 && (
          <Panel className="mt-6">
            <PanelHead
              title="我的订单"
              icon={<Receipt size={15} />}
              aside={<span className="num">{me.orders.length} 笔</span>}
            />
            <div className="divide-y divide-white/[.05]">
              {me.orders.map((order: Order) => (
                <div key={order.id} className="flex flex-wrap items-center gap-x-4 gap-y-1.5 px-5 py-3 text-xs">
                  <span className="num text-slate-400">{order.id.slice(0, 12)}</span>
                  <span className="text-slate-400">{timeOf(order.created)}</span>
                  <span className="text-slate-300">{order.credits} 次</span>
                  <span className="num text-slate-300">{yuan(order.amount_cents)}</span>
                  <Badge tone={order.status === "paid" ? "emerald" : order.status === "pending" ? "sky" : "slate"}>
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
                <Receipt size={22} className="text-slate-400" />
                <p>还没有订单。充值后，这里会显示支付状态和入账记录。</p>
              </div>
            </Empty>
          </div>
        )}

        {/* FAQ */}
        <section className="mt-16" aria-labelledby="faq-title">
          <h2 id="faq-title" className="mb-4 text-xl font-semibold text-slate-100">
            常见问题
          </h2>
          <div className="rounded-2xl border border-white/[.07] bg-white/[.02] px-6">
            {FAQ.map((item) => (
              <FaqItem key={item.q} q={item.q} a={item.a} />
            ))}
          </div>
        </section>

        {/* Self-host */}
        <div className="mt-12 flex items-start gap-3 rounded-xl border border-white/[.07] bg-white/[.02] p-5 text-xs leading-relaxed text-slate-400">
          <Server className="mt-0.5 shrink-0 text-accent" size={17} />
          <div>
            <span className="text-slate-200">也支持完全自托管。</span>{" "}
            整套 Pixal3D 推理、贴图重投影、任务队列和前端都可以跑在你自己的 GPU 机器上，数据不出内网。
            本页的额度只对当前实例生效；私有化部署与源码授权请走
            <Link to="/quickstart" className="mx-1 text-accent underline decoration-accent/40 underline-offset-2 hover:decoration-accent">
              部署指南
            </Link>
            里的联系入口。
          </div>
        </div>

        {/* Closing CTA */}
        <section className="relative mt-16 overflow-hidden rounded-3xl border border-white/10 px-6 py-12 text-center">
          <div
            className="pointer-events-none absolute inset-0"
            style={{
              background:
                "radial-gradient(60% 80% at 50% 0%, rgba(108,140,255,.2), transparent 70%), radial-gradient(40% 60% at 100% 100%, rgba(176,108,255,.12), transparent 70%)",
            }}
          />
          <div className="relative">
            <h2 className="text-2xl font-black tracking-tight md:text-3xl">
              先生成，再充值
            </h2>
            <p className="mx-auto mt-3 max-w-xl text-sm text-slate-400">
              从一张多视角图开始，看到效果后再决定充值多少。失败不扣额度。
            </p>
            <div className="mt-6 flex flex-wrap items-center justify-center gap-3">
              <Link to="/generate" className="btn-primary">
                开始建场 <ArrowRight size={14} />
              </Link>
              <button type="button" onClick={() => openBuy()} className="btn-ghost">
                <CreditCard size={15} /> 查看充值
              </button>
            </div>
          </div>
        </section>

        <div className="mt-8 flex items-center justify-center gap-2 text-[11px] text-slate-400">
          <ShieldCheck size={12} /> 支付回调验签 · 金额校验 · 幂等入账
        </div>
      </div>

      </main>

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
