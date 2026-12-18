import { useState } from "react";
import { Link } from "react-router-dom";
import { ArrowLeft, Loader2, Mail } from "lucide-react";
import Nav from "../components/Nav";
import { api } from "../api";

export default function ForgotPassword() {
  const [email, setEmail] = useState("");
  const [busy, setBusy] = useState(false);
  const [sent, setSent] = useState(false);
  const [configured, setConfigured] = useState(true);
  const [error, setError] = useState("");

  async function submit(e: React.FormEvent) {
    e.preventDefault();
    setBusy(true);
    setError("");
    try {
      const result = await api.forgotPassword(email.trim());
      setConfigured(result.emailConfigured);
      setSent(true);
    } catch (err) {
      setError(err instanceof Error ? err.message.replace(/^\d{3}:\s*/, "") : "请求失败。");
    } finally {
      setBusy(false);
    }
  }

  const input =
    "w-full rounded-xl border border-white/10 bg-black/30 px-4 py-3 text-sm text-slate-100 outline-none transition placeholder:text-slate-600 focus:border-accent/60 focus:ring-2 focus:ring-accent/15";

  return (
    <main className="min-h-screen page-bg text-slate-200">
      <Nav />
      <div className="mx-auto max-w-md px-5 py-24">
        <Link to="/signup?mode=login" className="inline-flex items-center gap-2 text-sm text-slate-400 hover:text-white">
          <ArrowLeft size={16} /> 返回登录
        </Link>
        <div className="glass mt-6 p-7">
          <h1 className="text-xl font-semibold">找回密码</h1>
          {sent ? (
            <div className="mt-4">
              <p className="text-sm leading-relaxed text-slate-400">
                {configured
                  ? "如果该邮箱已注册，你会收到一封包含重置链接的邮件（1 小时内有效）。请同时检查垃圾邮件目录。"
                  : "邮件服务尚未配置，暂时无法发送重置邮件，请联系管理员。"}
              </p>
            </div>
          ) : (
            <form onSubmit={submit} className="mt-4 grid gap-3">
              <p className="text-xs leading-relaxed text-slate-500">
                输入注册邮箱，我们会发送重置密码的链接。
              </p>
              <input
                className={input}
                type="email"
                required
                placeholder="邮箱"
                value={email}
                onChange={(e) => setEmail(e.target.value)}
              />
              {error && <p className="text-xs text-rose-300">{error}</p>}
              <button type="submit" disabled={busy} className="btn-primary mt-1 w-full">
                {busy ? <Loader2 size={15} className="animate-spin" /> : <Mail size={15} />}
                发送重置邮件
              </button>
            </form>
          )}
        </div>
      </div>
    </main>
  );
}
