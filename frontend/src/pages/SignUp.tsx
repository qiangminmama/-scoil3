import { useEffect, useState } from "react";
import { Link, useNavigate, useSearchParams } from "react-router-dom";
import { ArrowRight, Check, Coins, Github, Loader2, Mail, ShieldCheck, Sparkles } from "lucide-react";
import Nav from "../components/Nav";
import Footer from "../components/Footer";
import { api } from "../api";
import { authChanged, useAuth } from "../auth";

type Mode = "register" | "login";

const BENEFITS = [
  "注册即送试用额度，任务、订单和余额都绑定到账号",
  "生成任务需要登录，额度在账号内统一结算，换设备也不会丢",
  "失败的建场自动退回额度，不重复扣费",
];

function authError(err: unknown): string {
  const message = err instanceof Error ? err.message : "请求失败，请稍后再试。";
  return message.replace(/^\d{3}:\s*/, "");
}

export default function SignUp() {
  const [params] = useSearchParams();
  const navigate = useNavigate();
  const { user, github } = useAuth();
  const [mode, setMode] = useState<Mode>(params.get("mode") === "login" ? "login" : "register");
  const [email, setEmail] = useState("");
  const [password, setPassword] = useState("");
  const [name, setName] = useState("");
  const [busy, setBusy] = useState(false);
  const [error, setError] = useState("");
  const [sentTo, setSentTo] = useState("");
  const [resending, setResending] = useState(false);
  const [notice, setNotice] = useState("");
  const next = params.get("next") || "/pricing";
  const safeNext = next.startsWith("/") && !next.startsWith("//") ? next : "/pricing";

  // Already signed in: nothing to do here.
  useEffect(() => {
    if (user) navigate(safeNext, { replace: true });
  }, [user, safeNext, navigate]);

  async function submit(e: React.FormEvent) {
    e.preventDefault();
    setBusy(true);
    setError("");
    try {
      if (mode === "register") {
        const result = await api.register(email.trim(), password, name.trim() || undefined);
        authChanged();
        if (result.verificationSent) {
          setSentTo(email.trim());
          return;
        }
      } else {
        await api.login(email.trim(), password);
        authChanged();
      }
      navigate(safeNext, { replace: true });
    } catch (err) {
      setError(authError(err));
    } finally {
      setBusy(false);
    }
  }

  const input =
    "w-full rounded-xl border border-white/10 bg-black/30 px-4 py-3 text-sm text-slate-100 outline-none transition placeholder:text-slate-600 focus:border-accent/60 focus:ring-2 focus:ring-accent/15";

  return (
    <div className="min-h-screen page-bg text-slate-200">
      <Nav />
      <main className="relative overflow-hidden pt-14">
        <div className="pointer-events-none absolute inset-0 grid-bg" />
        <div
          className="pointer-events-none absolute inset-0"
          style={{
            background:
              "radial-gradient(45% 55% at 20% 10%, rgba(108,140,255,.16), transparent 65%), radial-gradient(35% 45% at 90% 90%, rgba(176,108,255,.12), transparent 65%)",
          }}
        />

        <div className="relative mx-auto grid min-h-[calc(100vh-3.5rem)] max-w-6xl items-center gap-12 px-5 py-16 md:px-6 lg:grid-cols-2">
          {/* Left: value proposition */}
          <section className="hidden lg:block">
            <p className="eyebrow mb-3">GET STARTED · 免费注册</p>
            <h1 className="text-4xl font-black leading-tight tracking-tight">
              图片进，<span className="hero-gradient-text">3D 场景出</span>
            </h1>
            <p className="mt-4 max-w-md text-sm leading-relaxed text-slate-400">
              注册后，你的建场任务、订单和额度都会记在自己的账号下。先免费体验，再按需充值。
            </p>
            <ul className="mt-8 space-y-3">
              {BENEFITS.map((item) => (
                <li key={item} className="flex items-start gap-2.5 text-sm text-slate-300">
                  <Check size={16} className="mt-0.5 shrink-0 text-emerald-400" />
                  {item}
                </li>
              ))}
            </ul>
            <div className="mt-10 flex items-center gap-6 text-xs text-slate-500">
              <span className="flex items-center gap-1.5">
                <Coins size={13} className="text-emerald-400" /> 按次计费，不订阅
              </span>
              <span className="flex items-center gap-1.5">
                <ShieldCheck size={13} /> 数据归属你的账号
              </span>
            </div>
          </section>

          {/* Right: form */}
          <section className="mx-auto w-full max-w-md">
            <div className="glass-strong p-7 md:p-8">
              <div className="mb-6 flex items-center gap-2 rounded-xl border border-white/10 bg-black/30 p-1 text-sm">
                {(["register", "login"] as const).map((item) => (
                  <button
                    key={item}
                    type="button"
                    onClick={() => {
                      setMode(item);
                      setError("");
                    }}
                    className={`flex-1 rounded-lg px-3 py-2 font-medium transition ${
                      mode === item ? "accent-gradient text-white" : "text-slate-400 hover:text-slate-200"
                    }`}
                  >
                    {item === "register" ? "注册" : "登录"}
                  </button>
                ))}
              </div>

              <h2 className="text-xl font-semibold text-slate-100">
                {mode === "register" ? "创建你的账号" : "欢迎回来"}
              </h2>
              <p className="mt-1 text-xs text-slate-500">
                {mode === "register" ? "已有账号？" : "还没有账号？"}
                <button
                  type="button"
                  className="ml-1 text-accent hover:underline"
                  onClick={() => {
                    setMode(mode === "register" ? "login" : "register");
                    setError("");
                  }}
                >
                  {mode === "register" ? "去登录" : "免费注册"}
                </button>
              </p>

              {sentTo ? (
                <div className="mt-6 rounded-xl border border-emerald-400/25 bg-emerald-400/[.06] p-5">
                  <p className="flex items-center gap-2 text-sm font-medium text-emerald-200">
                    <Mail size={15} /> 验证邮件已发送
                  </p>
                  <p className="mt-2 text-xs leading-relaxed text-slate-400">
                    我们已向 <span className="text-slate-200">{sentTo}</span> 发送验证链接，24 小时内有效。
                    完成验证后即可使用额度生成模型。
                  </p>
                  {notice && <p className="mt-2 text-xs text-emerald-300">{notice}</p>}
                  <div className="mt-4 flex flex-wrap gap-2">
                    <button
                      type="button"
                      className="btn-ghost !px-3 !py-1.5 text-xs"
                      disabled={resending}
                      onClick={async () => {
                        setResending(true);
                        setNotice("");
                        try {
                          await api.requestVerification(sentTo);
                          setNotice("已重新发送，请查收邮件（含垃圾箱）。");
                        } catch (err) {
                          setNotice(authError(err));
                        } finally {
                          setResending(false);
                        }
                      }}
                    >
                      {resending ? "发送中…" : "重新发送"}
                    </button>
                    <Link to="/generate" className="btn-primary !px-3 !py-1.5 text-xs">
                      去生成
                    </Link>
                  </div>
                </div>
              ) : (
              <form onSubmit={submit} className="mt-6 grid gap-3">
                {mode === "register" && (
                  <input
                    className={input}
                    placeholder="昵称（可选）"
                    value={name}
                    maxLength={80}
                    onChange={(e) => setName(e.target.value)}
                  />
                )}
                <input
                  className={input}
                  type="email"
                  required
                  placeholder="邮箱"
                  autoComplete="email"
                  value={email}
                  onChange={(e) => setEmail(e.target.value)}
                />
                <input
                  className={input}
                  type="password"
                  required
                  minLength={mode === "register" ? 8 : 1}
                  placeholder={mode === "register" ? "密码（至少 8 位）" : "密码"}
                  autoComplete={mode === "register" ? "new-password" : "current-password"}
                  value={password}
                  onChange={(e) => setPassword(e.target.value)}
                />

                {error && (
                  <p role="alert" className="text-xs text-rose-300">
                    {error}
                  </p>
                )}

                <button type="submit" disabled={busy} className="btn-primary mt-1 w-full">
                  {busy ? <Loader2 size={15} className="animate-spin" /> : <Mail size={15} />}
                  {mode === "register" ? "注册并继续" : "登录"}
                  {!busy && <ArrowRight size={14} />}
                </button>
                {mode === "login" && (
                  <Link to="/forgot" className="text-center text-[11px] text-slate-500 hover:text-accent">
                    忘记密码？
                  </Link>
                )}
              </form>
              )}

              {github && (
                <>
                  <div className="my-5 flex items-center gap-3 text-[11px] text-slate-500">
                    <span className="h-px flex-1 bg-white/10" />
                    或
                    <span className="h-px flex-1 bg-white/10" />
                  </div>
                  <a href={api.githubLoginUrl} className="btn-ghost w-full">
                    <Github size={15} /> 使用 GitHub 继续
                  </a>
                </>
              )}

              <p className="mt-6 text-center text-[11px] leading-relaxed text-slate-600">
                {mode === "register" ? "注册后请查收验证邮件，完成验证即可开始生成。" : "登录后可在账号内查看订单与额度。"}
              </p>
            </div>

            <div className="mt-6 flex items-center justify-center gap-2 text-xs text-slate-500">
              <Sparkles size={12} className="text-accent" />
              <span>没有账号也能先看看</span>
              <Link to="/pricing" className="text-accent hover:underline">
                查看充值套餐
              </Link>
            </div>
          </section>
        </div>
      </main>
      <Footer />
    </div>
  );
}
