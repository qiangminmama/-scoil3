import { useEffect, useState } from "react";
import { QRCodeSVG } from "qrcode.react";
import {
  AlertTriangle,
  ArrowRight,
  CheckCircle2,
  CreditCard,
  ExternalLink,
  Loader2,
  QrCode,
  ShieldCheck,
  X,
} from "lucide-react";
import { api, type BillingInfo, type Order } from "../api";
import { billingChanged } from "../billing";

const PROVIDER_LABEL: Record<string, string> = {
  alipay: "支付宝",
  stripe: "Stripe Checkout",
  unconfigured: "支付通道未开通",
};

function yuan(cents: number): string {
  return `¥${(cents / 100).toFixed(2)}`;
}

function paymentError(err: unknown): string {
  const message = err instanceof Error ? err.message : "支付请求失败。";
  if (message.startsWith("503:")) return `支付通道未配置：${message.slice(4).trim()}`;
  if (message.startsWith("502:")) return `支付服务暂不可用：${message.slice(4).trim()}`;
  return message;
}

export function PayModal({
  open,
  onClose,
  onPaid,
  initialPlan,
  initialOrderId,
}: {
  open: boolean;
  onClose: () => void;
  onPaid?: () => void;
  initialPlan?: string | null;
  initialOrderId?: string | null;
}) {
  const [info, setInfo] = useState<BillingInfo | null>(null);
  const [selected, setSelected] = useState<string>(initialPlan ?? "standard");
  const [order, setOrder] = useState<Order | null>(null);
  const [credits, setCredits] = useState<number | null>(null);
  const [busy, setBusy] = useState<"create" | "resume" | "alipay" | null>(null);
  const [error, setError] = useState("");
  const [paid, setPaid] = useState(false);

  useEffect(() => {
    if (!open) return;
    setPaid(false);
    setError("");
    setBusy(null);
    setOrder(null);
    setSelected(initialPlan ?? "standard");
    void api
      .billingPlans()
      .then(setInfo)
      .catch((err) => setError(paymentError(err)));
    void api
      .billingMe()
      .then((me) => setCredits(me.credits))
      .catch(() => undefined);
  }, [open, initialPlan]);

  useEffect(() => {
    if (!open || !initialOrderId) return;
    let active = true;
    setBusy("resume");
    api
      .order(initialOrderId)
      .then((next) => {
        if (!active) return;
        setOrder(next);
        if (next.status === "paid") {
          setPaid(true);
          billingChanged();
          void api.billingMe().then((me) => setCredits(me.credits)).catch(() => undefined);
        }
      })
      .catch((err) => active && setError(paymentError(err)))
      .finally(() => active && setBusy(null));
    return () => {
      active = false;
    };
  }, [open, initialOrderId]);

  // Poll a pending order; webhook settlement can land a few seconds later.
  useEffect(() => {
    if (!open || !order || order.status !== "pending") return;
    let active = true;
    const timer = window.setInterval(() => {
      api
        .order(order.id)
        .then((next) => {
          if (!active) return;
          setOrder(next);
          if (next.status === "paid") {
            setPaid(true);
            billingChanged();
            void api.billingMe().then((me) => setCredits(me.credits)).catch(() => undefined);
            onPaid?.();
          }
        })
        .catch(() => undefined);
    }, 2500);
    return () => {
      active = false;
      window.clearInterval(timer);
    };
  }, [open, order?.id, order?.status]);

  useEffect(() => {
    if (!open) return;
    const close = (event: KeyboardEvent) => event.key === "Escape" && onClose();
    window.addEventListener("keydown", close);
    return () => window.removeEventListener("keydown", close);
  }, [open, onClose]);

  if (!open) return null;

  async function start() {
    if (busy) return;
    setBusy("create");
    setError("");
    try {
      const next = await api.createOrder(selected);
      setOrder(next);
    } catch (err) {
      setError(paymentError(err));
    } finally {
      setBusy(null);
    }
  }

  async function openCashier() {
    if (!order || busy) return;
    setBusy("alipay");
    setError("");
    try {
      // The API returns the HTML form that alipay.trade.page.pay produced.
      // Rendering and submitting it here is what actually opens the cashier.
      const html = await api.alipayForm(order.id);
      const container = document.createElement("div");
      container.style.cssText =
        "position:fixed;inset:0;z-index:2147483647;background:#fff";
      container.innerHTML = html;
      document.body.appendChild(container);
      const form = container.querySelector("form");
      if (!form) {
        container.remove();
        throw new Error("支付宝未返回可提交的支付表单。");
      }
      form.submit();
    } catch (err) {
      setError(paymentError(err));
      setBusy(null);
    }
  }

  const plan = info?.plans.find((item) => item.id === (order?.plan ?? selected));

  return (
    <div
      role="dialog"
      aria-modal="true"
      aria-label="购买建场额度"
      onClick={onClose}
      className="fixed inset-0 z-50 grid place-items-center overflow-y-auto bg-black/75 p-4 backdrop-blur-sm"
    >
      <div
        onClick={(event) => event.stopPropagation()}
        className="panel-strong my-8 w-full max-w-2xl overflow-hidden shadow-glow-soft"
      >
        <header className="flex items-start gap-3 border-b border-white/[.06] px-5 py-4">
          <span className="mt-0.5 grid h-8 w-8 place-items-center rounded-lg bg-accent/15 text-accent">
            <CreditCard size={16} />
          </span>
          <div className="min-w-0">
            <h2 className="text-base font-semibold text-slate-100">购买建场额度</h2>
            <p className="mt-0.5 text-xs text-slate-500">
              1 次额度 = 一次多视角图生成 + 三维重建 + GLB 导出。生成失败自动退回。
            </p>
          </div>
          <div className="ml-auto flex items-center gap-3">
            {credits != null && (
              <span className="hidden rounded-full border border-white/10 px-2.5 py-1 text-[11px] text-slate-300 sm:inline">
                当前剩余 <span className="num text-slate-100">{credits}</span> 次
              </span>
            )}
            <button type="button" onClick={onClose} className="btn-quiet" aria-label="关闭">
              <X size={16} />
            </button>
          </div>
        </header>

        {error && (
          <div className="flex items-start gap-2 border-b border-rose-400/20 bg-rose-400/[.08] px-5 py-3 text-xs leading-relaxed text-rose-200">
            <AlertTriangle size={14} className="mt-0.5 shrink-0" />
            <span className="break-words">{error}</span>
          </div>
        )}

        {paid ? (
          <div className="px-6 py-12 text-center">
            <CheckCircle2 size={34} className="mx-auto text-emerald-400" />
            <h3 className="mt-4 text-lg font-semibold text-slate-100">支付成功，额度已到账</h3>
            <p className="mt-2 text-sm text-slate-400">
              当前剩余 <span className="num text-slate-100">{credits ?? "—"}</span> 次建场额度。
            </p>
            <div className="mt-6 flex justify-center gap-3">
              <button type="button" className="btn-primary" onClick={onClose}>
                开始建场 <ArrowRight size={15} />
              </button>
            </div>
          </div>
        ) : order ? (
          <div className="px-5 py-5">
            <div className="flex flex-wrap items-center justify-between gap-3 rounded-xl border border-white/[.07] bg-black/25 px-4 py-3">
              <div>
                <div className="text-sm text-slate-200">{plan?.name ?? order.plan}</div>
                <div className="mt-0.5 text-[11px] text-slate-500">
                  {order.credits} 次额度 · 订单 {order.id.slice(0, 12)}
                </div>
              </div>
              <div className="text-right">
                <div className="num text-2xl font-semibold text-slate-100">
                  {yuan(order.amount_cents)}
                </div>
                <div className="text-[11px] text-slate-500">
                  {PROVIDER_LABEL[order.provider] ?? order.provider}
                </div>
              </div>
            </div>

            {order.status === "pending" && order.provider === "alipay" && (
              <div className="mt-4 grid place-items-center rounded-xl border border-white/10 bg-white p-5">
                {order.qr_code ? (
                  <>
                    <QRCodeSVG value={order.qr_code} size={208} level="M" />
                    <p className="mt-3 text-xs text-slate-600">用支付宝扫码完成支付，到账后本页自动更新。</p>
                  </>
                ) : order.pay_url ? (
                  <>
                    <button
                      type="button"
                      onClick={() => void openCashier()}
                      disabled={busy !== null}
                      className="btn-primary"
                    >
                      {busy === "alipay" ? (
                        <Loader2 size={15} className="animate-spin" />
                      ) : (
                        <ExternalLink size={15} />
                      )}
                      {busy === "alipay" ? "正在打开收银台…" : "前往支付宝收银台"}
                    </button>
                    <a
                      href={order.pay_url}
                      target="_blank"
                      rel="noreferrer"
                      className="mt-2 text-xs text-slate-500 underline"
                    >
                      打不开收银台？点此在新窗口支付
                    </a>
                  </>
                ) : (
                  <p className="flex items-center gap-2 text-xs text-slate-600">
                    <QrCode size={14} /> 正在获取支付二维码…
                  </p>
                )}
              </div>
            )}

            {order.status === "pending" && order.provider === "stripe" && (
              <div className="mt-4 rounded-xl border border-white/10 bg-black/25 p-4 text-center">
                <p className="text-xs leading-relaxed text-slate-400">
                  Stripe 托管收银台会在新页面完成支付，成功后自动回到本页。
                </p>
                {order.pay_url ? (
                  <a href={order.pay_url} className="btn-primary mt-3">
                    <ExternalLink size={15} /> 前往 Stripe 支付
                  </a>
                ) : (
                  <Loader2 size={16} className="mx-auto mt-3 animate-spin text-slate-500" />
                )}
              </div>
            )}

            {order.status !== "pending" && (
              <div className="mt-4 rounded-xl border border-rose-400/20 bg-rose-400/[.06] px-4 py-3 text-xs text-rose-200">
                订单状态：{order.status}。请重新选择套餐下单。
              </div>
            )}

            <div className="mt-4 flex flex-wrap items-center gap-3 text-[11px] text-slate-500">
              <span className="inline-flex items-center gap-1">
                <ShieldCheck size={12} /> 支付回调验签 + 金额校验 + 幂等发额度
              </span>
              <button
                type="button"
                className="btn-quiet ml-auto"
                onClick={() => {
                  setOrder(null);
                  setError("");
                }}
              >
                重新选择套餐
              </button>
            </div>
          </div>
        ) : (
          <div className="px-5 py-5">
            <div className="grid gap-2.5 sm:grid-cols-3">
              {(info?.plans ?? []).map((item) => {
                const active = selected === item.id;
                return (
                  <button
                    key={item.id}
                    type="button"
                    onClick={() => setSelected(item.id)}
                    className={`relative rounded-xl border p-4 text-left transition ${
                      active
                        ? "border-accent/60 bg-accent/10"
                        : "border-white/[.08] bg-white/[.02] hover:border-white/20"
                    }`}
                  >
                    {item.highlight && (
                      <span className="absolute right-2 top-2 rounded-full bg-accent/20 px-1.5 py-0.5 text-[9px] text-indigo-200">
                        推荐
                      </span>
                    )}
                    <div className="text-sm font-medium text-slate-200">{item.name}</div>
                    <div className="num mt-2 text-2xl font-bold text-slate-100">
                      ¥{item.price}
                    </div>
                    <div className="mt-0.5 text-[11px] text-slate-500">
                      {item.credits} 次 · 约 ¥{item.unit}/次
                    </div>
                    <div className="mt-2 text-[11px] leading-relaxed text-slate-500">{item.note}</div>
                    <span
                      className={`absolute bottom-3 right-3 grid h-4 w-4 place-items-center rounded-full border ${
                        active ? "border-accent bg-accent text-white" : "border-white/20 text-transparent"
                      }`}
                    >
                      <CheckCircle2 size={11} />
                    </span>
                  </button>
                );
              })}
              {!info && (
                <div className="col-span-full flex items-center gap-2 py-8 text-sm text-slate-500">
                  <Loader2 size={15} className="animate-spin" /> 正在读取价格…
                </div>
              )}
            </div>

            {info?.provider === "unconfigured" && (
              <p className="mt-4 flex items-start gap-2 rounded-lg border border-amber-400/20 bg-amber-400/[.05] px-3 py-2 text-[11px] leading-relaxed text-amber-100/80">
                <AlertTriangle size={13} className="mt-0.5 shrink-0" />
                支付通道正在开通中，暂时无法下单。已购买的额度与账号余额不受影响。
              </p>
            )}

            <div className="mt-5 flex flex-wrap items-center gap-3 border-t border-white/[.06] pt-4">
              <button
                type="button"
                onClick={() => void start()}
                disabled={busy !== null || !info || info.provider === "unconfigured"}
                className="btn-primary"
              >
                {busy === "create" ? <Loader2 size={15} className="animate-spin" /> : <CreditCard size={15} />}
                {busy === "create" ? "正在创建订单…" : `去支付 ${plan ? `¥${plan.price}` : ""}`}
              </button>
              <span className="text-[11px] text-slate-500">
                {info ? PROVIDER_LABEL[info.provider] : ""} · 30 分钟内有效
              </span>
              <span className="ml-auto inline-flex items-center gap-1 text-[11px] text-slate-600">
                <ShieldCheck size={12} /> 自部署，订单只存在你的数据库
              </span>
            </div>
          </div>
        )}
      </div>
    </div>
  );
}
