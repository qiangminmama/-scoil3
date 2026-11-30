import { useState } from "react";
import { MessageSquare, Send, X } from "lucide-react";
import { useI18n } from "../i18n";

type Kind = "support" | "order" | "business";

/**
 * Floating support button (bottom-right, Spline-style) + inquiry modal.
 * Submits to POST /api/inquiries { kind, name, email, message, plan }.
 */
export function SupportFab() {
  const { t } = useI18n();
  const [open, setOpen] = useState(false);
  const [kind, setKind] = useState<Kind>("support");
  const [name, setName] = useState("");
  const [email, setEmail] = useState("");
  const [message, setMessage] = useState("");
  const [sending, setSending] = useState(false);
  const [done, setDone] = useState(false);
  const [err, setErr] = useState("");

  async function submit() {
    if (!name.trim() || !email.includes("@") || !message.trim()) {
      setErr(t("请填写姓名、有效邮箱和内容"));
      return;
    }
    setSending(true);
    setErr("");
    try {
      const r = await fetch("/api/inquiries", {
        method: "POST",
        headers: { "Content-Type": "application/json" },
        body: JSON.stringify({ kind, name, email, message }),
      });
      if (!r.ok) {
        const d = await r.json().catch(() => ({}));
        throw new Error(typeof d.detail === "string" ? d.detail : `HTTP ${r.status}`);
      }
      setDone(true);
      setName(""); setEmail(""); setMessage("");
    } catch (e) {
      setErr(t("提交失败") + ": " + (e as Error).message);
    } finally {
      setSending(false);
    }
  }

  const KINDS: [Kind, string][] = [
    ["support", t("联系客服")],
    ["order", t("部署订单")],
    ["business", t("商务合作")],
  ];

  return (
    <>
      <button
        className="fixed bottom-5 right-5 z-40 w-12 h-12 rounded-full accent-gradient text-white shadow-glow-cyan flex items-center justify-center hover:scale-105 transition-transform"
        title={t("联系客服")}
        onClick={() => { setOpen(true); setDone(false); }}
      >
        <MessageSquare size={20} />
      </button>

      {open && (
        <div className="fixed inset-0 z-50 bg-charcoal/70 backdrop-blur-sm flex items-center justify-center" onClick={() => setOpen(false)}>
          <div className="glass p-6 w-[440px] relative" onClick={(e) => e.stopPropagation()}>
            <button className="absolute right-3 top-3 text-slate-500 hover:text-slate-200 text-lg" onClick={() => setOpen(false)}>
              <X size={18} />
            </button>
            <div className="font-bold mb-1">{kind === "order" ? t("部署订单") : kind === "business" ? t("商务合作") : t("联系客服")}</div>
            <div className="text-slate-500 text-xs mb-4">
              {t("留下你的联系方式和需求,我们会尽快回复。")}
            </div>

            <div className="flex gap-1.5 mb-4">
              {KINDS.map(([k, label]) => (
                <button
                  key={k}
                  className={`px-2.5 py-1 rounded-lg text-[11.5px] border transition-colors ${
                    kind === k
                      ? "bg-accent/20 border-accent/60 text-accent"
                      : "border-white/10 text-slate-400 hover:bg-white/5"
                  }`}
                  onClick={() => setKind(k)}
                >
                  {label}
                </button>
              ))}
            </div>

            {done ? (
              <div className="py-8 text-center">
                <CheckOK />
                <div className="text-emerald-300 text-sm mt-3">{t("已提交,我们会尽快回复")}</div>
                <button className="btn-r mt-4" onClick={() => setOpen(false)}>{t("关闭")}</button>
              </div>
            ) : (
              <div className="space-y-3">
                <input
                  className="w-full bg-white/5 border border-white/10 rounded-lg px-3 py-2 text-sm focus:outline-none focus:border-accent/60"
                  placeholder={t("姓名")}
                  value={name}
                  onChange={(e) => setName(e.target.value)}
                />
                <input
                  className="w-full bg-white/5 border border-white/10 rounded-lg px-3 py-2 text-sm focus:outline-none focus:border-accent/60"
                  placeholder={t("邮箱")}
                  value={email}
                  onChange={(e) => setEmail(e.target.value)}
                />
                <textarea
                  className="w-full h-24 bg-white/5 border border-white/10 rounded-lg px-3 py-2 text-sm focus:outline-none focus:border-accent/60 resize-none"
                  placeholder={kind === "order" ? t("部署需求描述") : t("需求描述")}
                  value={message}
                  onChange={(e) => setMessage(e.target.value)}
                />
                {err && <div className="text-red-400/90 text-xs">{err}</div>}
                <button
                  className="w-full py-2.5 rounded-lg accent-gradient text-white font-semibold text-sm hover:brightness-110 transition disabled:opacity-50 inline-flex items-center justify-center gap-2"
                  disabled={sending}
                  onClick={submit}
                >
                  <Send size={14} /> {t("发送")}
                </button>
              </div>
            )}
          </div>
        </div>
      )}
    </>
  );
}

function CheckOK() {
  return (
    <span className="inline-flex w-12 h-12 rounded-full bg-emerald-400/15 items-center justify-center mx-auto">
      <svg width="24" height="24" viewBox="0 0 24 24" fill="none" stroke="#34d399" strokeWidth="2.4" strokeLinecap="round" strokeLinejoin="round">
        <path d="M20 6 9 17l-5-5" />
      </svg>
    </span>
  );
}

/** Order-intent modal launched from Pricing plans. */
export function OrderModal({
  plan,
  onClose,
}: {
  plan: string;
  onClose: () => void;
}) {
  const { t } = useI18n();
  const [name, setName] = useState("");
  const [email, setEmail] = useState("");
  const [message, setMessage] = useState("");
  const [sending, setSending] = useState(false);
  const [done, setDone] = useState(false);
  const [err, setErr] = useState("");

  async function submit() {
    if (!name.trim() || !email.includes("@")) {
      setErr(t("请填写姓名、有效邮箱和内容"));
      return;
    }
    setSending(true);
    setErr("");
    try {
      const r = await fetch("/api/inquiries", {
        method: "POST",
        headers: { "Content-Type": "application/json" },
        body: JSON.stringify({
          kind: "order",
          name,
          email,
          message: message || t("请与我联系确认部署细节。"),
          plan,
        }),
      });
      if (!r.ok) throw new Error(`HTTP ${r.status}`);
      setDone(true);
    } catch (e) {
      setErr(t("提交失败") + ": " + (e as Error).message);
    } finally {
      setSending(false);
    }
  }

  return (
    <div className="fixed inset-0 z-50 bg-charcoal/70 backdrop-blur-sm flex items-center justify-center" onClick={onClose}>
      <div className="glass p-6 w-[460px] relative" onClick={(e) => e.stopPropagation()}>
        <button className="absolute right-3 top-3 text-slate-500 hover:text-slate-200 text-lg" onClick={onClose}>
          <X size={18} />
        </button>
        <div className="text-[11px] font-mono text-accent mb-1">{plan}</div>
        <div className="font-bold mb-4">{t("部署订单")}</div>
        {done ? (
          <div className="py-8 text-center">
            <CheckOK />
            <div className="text-emerald-300 text-sm mt-3">{t("已提交,我们会尽快回复")}</div>
            <button className="btn-r mt-4" onClick={onClose}>{t("关闭")}</button>
          </div>
        ) : (
          <div className="space-y-3">
            <p className="text-slate-400 text-xs leading-relaxed">
              {t("提交后订单意向将进入部署队列,商务确认需求与付款方式后开始实施。")}
            </p>
            <input
              className="w-full bg-white/5 border border-white/10 rounded-lg px-3 py-2 text-sm focus:outline-none focus:border-accent/60"
              placeholder={t("姓名")}
              value={name}
              onChange={(e) => setName(e.target.value)}
            />
            <input
              className="w-full bg-white/5 border border-white/10 rounded-lg px-3 py-2 text-sm focus:outline-none focus:border-accent/60"
              placeholder={t("邮箱")}
              value={email}
              onChange={(e) => setEmail(e.target.value)}
            />
            <textarea
              className="w-full h-20 bg-white/5 border border-white/10 rounded-lg px-3 py-2 text-sm focus:outline-none focus:border-accent/60 resize-none"
              placeholder={t("部署需求描述")}
              value={message}
              onChange={(e) => setMessage(e.target.value)}
            />
            {err && <div className="text-red-400/90 text-xs">{err}</div>}
            <button
              className="w-full py-2.5 rounded-lg accent-gradient text-white font-semibold text-sm hover:brightness-110 transition disabled:opacity-50"
              disabled={sending}
              onClick={submit}
            >
              {t("提交订单意向")}
            </button>
          </div>
        )}
      </div>
    </div>
  );
}
