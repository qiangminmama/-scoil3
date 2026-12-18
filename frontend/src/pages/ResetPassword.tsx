import { useState } from "react";
import { Link, useNavigate, useSearchParams } from "react-router-dom";
import { CheckCircle2, KeyRound, Loader2 } from "lucide-react";
import Nav from "../components/Nav";
import { api } from "../api";

export default function ResetPassword() {
  const [params] = useSearchParams();
  const navigate = useNavigate();
  const token = params.get("token") ?? "";
  const [password, setPassword] = useState("");
  const [confirm, setConfirm] = useState("");
  const [busy, setBusy] = useState(false);
  const [done, setDone] = useState(false);
  const [error, setError] = useState("");

  async function submit(e: React.FormEvent) {
    e.preventDefault();
    if (password !== confirm) {
      setError("两次输入的密码不一致。");
      return;
    }
    setBusy(true);
    setError("");
    try {
      await api.resetPassword(token, password);
      setDone(true);
    } catch (err) {
      setError(err instanceof Error ? err.message.replace(/^\d{3}:\s*/, "") : "重置失败。");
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
        <div className="glass p-7">
          <h1 className="text-xl font-semibold">设置新密码</h1>
          {!token ? (
            <p className="mt-4 text-sm text-slate-400">
              链接缺少令牌，请重新申请：<Link to="/forgot" className="text-accent hover:underline">找回密码</Link>
            </p>
          ) : done ? (
            <div className="mt-4">
              <p className="flex items-center gap-2 text-sm text-emerald-300">
                <CheckCircle2 size={16} /> 密码已重置，其他设备上的登录已失效。
              </p>
              <button type="button" className="btn-primary mt-5 w-full" onClick={() => navigate("/signup?mode=login")}>
                去登录
              </button>
            </div>
          ) : (
            <form onSubmit={submit} className="mt-4 grid gap-3">
              <input
                className={input}
                type="password"
                required
                minLength={8}
                placeholder="新密码（至少 8 位）"
                autoComplete="new-password"
                value={password}
                onChange={(e) => setPassword(e.target.value)}
              />
              <input
                className={input}
                type="password"
                required
                minLength={8}
                placeholder="再次输入新密码"
                autoComplete="new-password"
                value={confirm}
                onChange={(e) => setConfirm(e.target.value)}
              />
              {error && <p className="text-xs text-rose-300">{error}</p>}
              <button type="submit" disabled={busy} className="btn-primary mt-1 w-full">
                {busy ? <Loader2 size={15} className="animate-spin" /> : <KeyRound size={15} />}
                保存新密码
              </button>
            </form>
          )}
        </div>
      </div>
    </main>
  );
}
