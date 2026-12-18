import { useEffect, useState } from "react";
import { Link, useSearchParams } from "react-router-dom";
import { ArrowLeft, CheckCircle2, Loader2, XCircle } from "lucide-react";
import Nav from "../components/Nav";
import { api, type Order } from "../api";

/**
 * Alipay return_url landing page. The sync redirect only tells us the user is
 * back; the paid state must be confirmed by the server querying Alipay.
 */
export default function PayReturn() {
  const [params] = useSearchParams();
  const orderId = params.get("order") ?? "";
  const [order, setOrder] = useState<Order | null>(null);
  const [message, setMessage] = useState("正在向支付宝确认支付结果…");
  const [tone, setTone] = useState<"wait" | "ok" | "warn">("wait");

  useEffect(() => {
    if (!orderId) {
      setMessage("缺少订单号，请回到价格页查看订单。");
      setTone("warn");
      return;
    }
    let active = true;
    let timer: number | undefined;
    let attempts = 0;
    const poll = async () => {
      try {
        const result = await api.orderStatus(orderId);
        if (!active) return;
        setOrder({
          id: result.id,
          status: result.status as Order["status"],
          plan: result.plan,
          credits: result.credits,
          amount_cents: result.amount_cents,
          currency: result.currency,
        } as Order);
        if (result.status === "paid") {
          setMessage("支付成功，额度已到账。");
          setTone("ok");
          return;
        }
        attempts += 1;
        if (attempts < 8) {
          setMessage("已返回商城，正在确认支付结果…");
          timer = window.setTimeout(() => void poll(), 2000);
        } else {
          setMessage("暂未确认到支付结果。如已完成付款，请稍后在订单列表刷新。");
          setTone("warn");
        }
      } catch (err) {
        if (!active) return;
        setMessage(err instanceof Error ? err.message : "查询订单失败。");
        setTone("warn");
      }
    };
    void poll();
    return () => {
      active = false;
      window.clearTimeout(timer);
    };
  }, [orderId]);

  return (
    <main className="min-h-screen page-bg text-slate-100">
      <Nav />
      <div className="mx-auto max-w-xl px-5 py-28 md:px-6">
        <Link to="/pricing" className="inline-flex items-center gap-2 text-sm text-slate-400 hover:text-white">
          <ArrowLeft size={16} /> 返回价格页
        </Link>
        <div className="mt-8 rounded-2xl border border-white/[.08] bg-white/[.02] p-8 text-center">
          {tone === "wait" ? (
            <Loader2 size={30} className="mx-auto animate-spin text-accent" />
          ) : tone === "ok" ? (
            <CheckCircle2 size={30} className="mx-auto text-emerald-400" />
          ) : (
            <XCircle size={30} className="mx-auto text-amber-300" />
          )}
          <h1 className="mt-5 text-xl font-semibold">支付结果</h1>
          <p className="mt-3 text-sm leading-relaxed text-slate-400">{message}</p>
          {order && (
            <p className="mt-4 font-mono text-xs text-slate-500">
              订单 {order.id.slice(0, 12)} · {order.credits} 次 · ¥
              {(order.amount_cents / 100).toFixed(2)} · {order.status}
            </p>
          )}
          <div className="mt-7 flex flex-wrap justify-center gap-3">
            <Link to="/pricing" className="btn-primary">查看订单与额度</Link>
            <Link to="/generate" className="btn-ghost">去生成模型</Link>
          </div>
        </div>
      </div>
    </main>
  );
}
