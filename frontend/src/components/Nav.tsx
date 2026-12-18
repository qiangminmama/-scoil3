import { useEffect, useState } from "react";
import { Link, NavLink, useLocation } from "react-router-dom";
import { ArrowUpRight, LogOut, Menu, UserRound, Wallet, X } from "lucide-react";
import { useI18n } from "../i18n";
import { useBilling } from "../billing";
import { useAuth, authChanged } from "../auth";
import { api } from "../api";

const LINKS: { to: string; label: string; soon?: boolean }[] = [
  { to: "/", label: "首页" },
  { to: "/worlds", label: "3D 世界", soon: true },
  { to: "/features", label: "功能" },
  { to: "/jobs", label: "任务列表" },
  { to: "/gallery", label: "画廊" },
  { to: "/pricing", label: "定价" },
  { to: "/quickstart", label: "快速开始" },
];

export function Brand({ compact = false }: { compact?: boolean }) {
  return (
    <div
      className={`flex items-center font-bold tracking-wide ${
        compact ? "gap-2 text-[13px]" : "gap-2.5"
      }`}
    >
      <span
        className={`relative inline-block rounded-md accent-gradient ${
          compact ? "h-4 w-4" : "h-5 w-5"
        }`}
      >
        <span
          className={`absolute rounded-[3px] bg-charcoal/80 ${
            compact ? "inset-[4px]" : "inset-[5px]"
          }`}
        />
      </span>
      <span className={`text-slate-100 ${compact ? "text-[13px]" : ""}`}>Scoil3</span>
    </div>
  );
}

export default function Nav() {
  const { lang, setLang, t } = useI18n();
  const { me } = useBilling();
  const { user } = useAuth();
  const [open, setOpen] = useState(false);
  const location = useLocation();

  // A route change should always close the mobile sheet.
  useEffect(() => setOpen(false), [location.pathname]);

  async function signOut() {
    try {
      await api.logout();
    } finally {
      authChanged();
    }
  }

  return (
    <>
      <nav className="glass-nav fixed inset-x-0 top-0 z-40" aria-label="主导航">
      <div className="mx-auto flex h-14 max-w-6xl items-center justify-between px-5 md:px-6">
        <Link to="/" aria-label="Scoil3 首页">
          <Brand />
        </Link>

        <div className="hidden items-center gap-1 text-sm text-slate-400 lg:flex">
          {LINKS.map((l) => (
            <NavLink
              key={l.to}
              to={l.to}
              end={l.to === "/"}
              className={({ isActive }) =>
                `rounded-lg px-3 py-1.5 transition-colors ${
                  isActive ? "bg-white/[.06] text-slate-100" : "hover:bg-white/[.04] hover:text-slate-200"
                }`
              }
            >
              {t(l.label)}
              {l.soon && (
                <span className="ml-1 rounded bg-amber-400/15 px-1 py-0.5 text-[10px] text-amber-300">
                  待开放
                </span>
              )}
            </NavLink>
          ))}
        </div>

        <div className="flex items-center gap-2">
          <NavLink
            to="/map-3d"
            className="hidden whitespace-nowrap text-sm text-slate-400 transition-colors hover:text-white md:block"
          >
            {lang === "zh" ? "地图建模" : "Map to 3D"}
          </NavLink>
          {me?.enforce && (
            <Link
              to="/pricing"
              title="建场额度 · 去购买"
              className={`inline-flex items-center gap-1.5 rounded-lg border px-2.5 py-1 text-[11px] transition-colors ${
                me.credits > 0
                  ? "border-emerald-400/25 bg-emerald-400/[.08] text-emerald-200 hover:bg-emerald-400/[.14]"
                  : "border-amber-400/30 bg-amber-400/[.08] text-amber-200 hover:bg-amber-400/[.14]"
              }`}
            >
              <Wallet size={12} />
              <span className="num">{me.credits}</span>
              <span className="hidden sm:inline">次</span>
            </Link>
          )}
          {user ? (
            <div className="flex items-center gap-1.5">
              <span
                className="inline-flex max-w-[96px] items-center gap-1 truncate rounded-lg border border-white/10 px-2 py-1 text-[11px] text-slate-300 md:max-w-[140px]"
                title={user.email ?? user.name ?? ""}
              >
                <UserRound size={12} className="shrink-0" />
                <span className="truncate">{user.name ?? user.email ?? "已登录"}</span>
              </span>
              <button
                type="button"
                onClick={signOut}
                title="退出登录"
                aria-label="退出登录"
                className="rounded-lg p-1.5 text-slate-400 transition-colors hover:bg-white/5 hover:text-slate-200"
              >
                <LogOut size={14} />
              </button>
            </div>
          ) : (
            <Link
              to="/signup"
              className="whitespace-nowrap rounded-lg border border-white/10 px-2.5 py-1 text-[11px] text-slate-300 transition-colors hover:border-white/30 hover:text-white"
            >
              登录 / 注册
            </Link>
          )}
          <button
            className="rounded-lg border border-white/10 px-2.5 py-1 font-mono text-[11px] text-slate-400 transition-colors hover:border-white/30 hover:text-slate-200"
            onClick={() => setLang(lang === "zh" ? "en" : "zh")}
            title="切换语言 / switch language"
            type="button"
          >
            {lang === "zh" ? "EN" : "中文"}
          </button>
          <Link
            to="/generate"
            className="hidden items-center gap-1 rounded-lg accent-gradient px-4 py-1.5 text-sm font-semibold text-white transition hover:brightness-110 sm:inline-flex"
          >
            {t("生成 3D 模型")} <ArrowUpRight size={14} />
          </Link>
          <button
            type="button"
            aria-label={open ? "关闭导航" : "打开导航"}
            aria-expanded={open}
            onClick={() => setOpen((v) => !v)}
            className="rounded-lg border border-white/10 p-1.5 text-slate-300 transition-colors hover:bg-white/5 lg:hidden"
          >
            {open ? <X size={18} /> : <Menu size={18} />}
          </button>
        </div>
      </div>

      {open && (
        <div className="border-t border-white/[.06] bg-[rgba(9,13,23,.92)] px-5 py-4 backdrop-blur-2xl lg:hidden">
          <div className="grid gap-1">
            {LINKS.map((l) => (
              <NavLink
                key={l.to}
                to={l.to}
                end={l.to === "/"}
                className={({ isActive }) =>
                  `rounded-xl px-3 py-2.5 text-sm transition-colors ${
                    isActive ? "bg-accent/15 text-white" : "text-slate-300 hover:bg-white/5"
                  }`
                }
              >
                {t(l.label)}
                {l.soon && (
                  <span className="ml-1 rounded bg-amber-400/15 px-1 py-0.5 text-[10px] text-amber-300">
                    待开放
                  </span>
                )}
              </NavLink>
            ))}
            <NavLink
              to="/map-3d"
              className="rounded-xl px-3 py-2.5 text-sm text-slate-300 transition-colors hover:bg-white/5"
            >
              {lang === "zh" ? "地图建模" : "Map to 3D"}
            </NavLink>
          </div>
          <Link
            to="/generate"
            className="mt-3 flex items-center justify-center gap-1.5 rounded-xl accent-gradient px-4 py-2.5 text-sm font-semibold text-white"
          >
            {t("生成 3D 模型")} <ArrowUpRight size={15} />
          </Link>
          <div className="mt-3 border-t border-white/[.06] pt-3">
            {user ? (
              <div className="flex items-center justify-between text-sm text-slate-300">
                <span className="truncate">{user.name ?? user.email}</span>
                <button type="button" onClick={signOut} className="text-slate-400 hover:text-slate-200">
                  退出登录
                </button>
              </div>
            ) : (
              <Link
                to="/signup"
                className="block w-full rounded-xl border border-white/10 px-4 py-2.5 text-center text-sm text-slate-200 hover:bg-white/5"
              >
                登录 / 注册
              </Link>
            )}
          </div>
        </div>
      )}
    </nav>
    </>
  );
}
