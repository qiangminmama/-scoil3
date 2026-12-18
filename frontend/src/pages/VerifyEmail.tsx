import { useEffect, useState } from "react";
import { Link, useNavigate, useSearchParams } from "react-router-dom";
import { CheckCircle2, Loader2, MailCheck } from "lucide-react";
import Nav from "../components/Nav";
import { api } from "../api";
import { authChanged } from "../auth";

export default function VerifyEmail() {
  const [params] = useSearchParams();
  const navigate = useNavigate();
  const token = params.get("token") ?? "";
  const [busy, setBusy] = useState(false);
  const [done, setDone] = useState(false);
  const [error, setError] = useState("");

  useEffect(() => {
    setError("");
  }, [token]);

  async function confirm() {
    setBusy(true);
    setError("");
    try {
      await api.verifyEmail(token);
      authChanged();
      setDone(true);
    } catch (err) {
      setError(err instanceof Error ? err.message.replace(/^\d{3}:\s*/, "") : "验证失败。");
    } finally {
      setBusy(false);
    }
  }

  return (
    <main className="min-h-screen page-bg text-slate-200">
      <Nav />
      <div className="mx-auto max-w-md px-5 py-24">
        <div className="glass p-7 text-center">
          {!token ? (
            <>
              <MailCheck size={28} className="mx-auto text-slate-500" />
              <h1 className="mt-4 text-xl font-semibold">链接不完整</h1>
              <p className="mt-3 text-sm text-slate-400">
                缺少验证令牌，请回到 <Link to="/signup" className="text-accent hover:underline">注册页</Link> 重新发送验证邮件。
              </p>
            </>
          ) : done ? (
            <>
              <CheckCircle2 size={30} className="mx-auto text-emerald-400" />
              <h1 className="mt-4 text-xl font-semibold">邮箱验证成功</h1>
              <p className="mt-3 text-sm text-slate-400">账号已激活，可以开始生成模型了。</p>
              <button type="button" className="btn-primary mt-6 w-full" onClick={() => navigate("/generate")}>
                去生成
              </button>
            </>
          ) : (
            <>
              <MailCheck size={28} className="mx-auto text-accent" />
              <h1 className="mt-4 text-xl font-semibold">确认验证邮箱</h1>
              <p className="mt-3 text-sm leading-relaxed text-slate-400">
                点击下方按钮完成邮箱验证。这样做是为了防止邮件链接被安全扫描器自动打开而失效。
              </p>
              {error && <p className="mt-3 text-xs text-rose-300">{error}</p>}
              <button type="button" onClick={() => void confirm()} disabled={busy} className="btn-primary mt-6 w-full">
                {busy ? <Loader2 size={15} className="animate-spin" /> : <CheckCircle2 size={15} />}
                {busy ? "正在验证…" : "确认验证邮箱"}
              </button>
              <p className="mt-4 text-[11px] text-slate-500">
                链接失效？登录后在生成页点「重新发送」即可。
              </p>
            </>
          )}
        </div>
      </div>
    </main>
  );
}
