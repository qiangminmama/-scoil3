import { useEffect, useState } from "react";
import { Github, Loader2, Mail, X } from "lucide-react";
import { api } from "../api";
import { authChanged } from "../auth";

type Mode = "login" | "register";

function authError(err: unknown): string {
  const message = err instanceof Error ? err.message : "请求失败，请稍后再试。";
  return message.replace(/^\d{3}:\s*/, "");
}

export function AuthModal({
  open,
  onClose,
  github,
  initialMode = "login",
}: {
  open: boolean;
  onClose: () => void;
  github: boolean;
  initialMode?: Mode;
}) {
  const [mode, setMode] = useState<Mode>(initialMode);
  const [email, setEmail] = useState("");
  const [password, setPassword] = useState("");
  const [name, setName] = useState("");
  const [busy, setBusy] = useState(false);
  const [error, setError] = useState("");

  useEffect(() => {
    if (!open) return;
    setMode(initialMode);
    setError("");
    setPassword("");
  }, [open, initialMode]);

  useEffect(() => {
    if (!open) return;
    const onKey = (e: KeyboardEvent) => e.key === "Escape" && onClose();
    window.addEventListener("keydown", onKey);
    return () => window.removeEventListener("keydown", onKey);
  }, [open, onClose]);

  if (!open) return null;

  async function submit(e: React.FormEvent) {
    e.preventDefault();
    setBusy(true);
    setError("");
    try {
      if (mode === "register") {
        await api.register(email.trim(), password, name.trim() || undefined);
      } else {
        await api.login(email.trim(), password);
      }
      authChanged();
      onClose();
    } catch (err) {
      setError(authError(err));
    } finally {
      setBusy(false);
    }
  }

  const input =
    "w-full rounded-xl border border-white/10 bg-white/[.03] px-3 py-2 text-sm text-slate-100 outline-none transition focus:border-accent/60";

  return (
    <div
      className="fixed inset-0 z-50 flex items-center justify-center bg-black/60 p-4 backdrop-blur-sm"
      role="dialog"
      aria-modal="true"
      aria-label={mode === "login" ? "登录" : "注册"}
      onClick={onClose}
    >
      <div
        className="glass-strong w-full max-w-sm p-6"
        onClick={(e) => e.stopPropagation()}
      >
        <div className="mb-5 flex items-center justify-between">
          <h2 className="text-lg font-semibold text-slate-100">
            {mode === "login" ? "登录" : "注册账号"}
          </h2>
          <button
            type="button"
            onClick={onClose}
            aria-label="关闭"
            className="rounded-lg p-1 text-slate-400 hover:bg-white/5 hover:text-slate-200"
          >
            <X size={18} />
          </button>
        </div>

        <form onSubmit={submit} className="grid gap-3">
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

          <button
            type="submit"
            disabled={busy}
            className="flex items-center justify-center gap-2 rounded-xl accent-gradient px-4 py-2.5 text-sm font-semibold text-white transition hover:brightness-110 disabled:opacity-60"
          >
            {busy ? <Loader2 size={15} className="animate-spin" /> : <Mail size={15} />}
            {mode === "login" ? "邮箱登录" : "注册"}
          </button>
        </form>

        {github && (
          <>
            <div className="my-4 flex items-center gap-3 text-[11px] text-slate-500">
              <span className="h-px flex-1 bg-white/10" />
              或
              <span className="h-px flex-1 bg-white/10" />
            </div>
            <a
              href={api.githubLoginUrl}
              className="flex items-center justify-center gap-2 rounded-xl border border-white/10 px-4 py-2.5 text-sm text-slate-200 transition hover:bg-white/5"
            >
              <Github size={15} /> 使用 GitHub 登录
            </a>
          </>
        )}

        <p className="mt-5 text-center text-xs text-slate-500">
          {mode === "login" ? "还没有账号？" : "已有账号？"}
          <button
            type="button"
            className="ml-1 text-accent hover:underline"
            onClick={() => {
              setMode(mode === "login" ? "register" : "login");
              setError("");
            }}
          >
            {mode === "login" ? "注册" : "去登录"}
          </button>
        </p>
      </div>
    </div>
  );
}
