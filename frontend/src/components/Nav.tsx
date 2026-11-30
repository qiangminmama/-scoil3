import { useEffect, useState } from "react";
import { Link, NavLink, useLocation } from "react-router-dom";
import { ArrowUpRight, Menu, Wallet, X } from "lucide-react";
import { useI18n } from "../i18n";
import { useBilling } from "../billing";

const LINKS = [
  { to: "/", label: "首页" },
  { to: "/worlds", label: "3D 世界" },
  { to: "/features", label: "功能" },
  { to: "/jobs", label: "任务列表" },
  { to: "/gallery", label: "画廊" },
  { to: "/pricing", label: "定价" },
  { to: "/quickstart", label: "快速开始" },
];

export function Brand({ compact = false }: { compact?: boolean }) {
  return (
    <div className="flex items-center gap-2.5 font-bold tracking-wide">
      <span className="relative inline-block h-5 w-5 rounded-md accent-gradient">
        <span className="absolute inset-[5px] rounded-[3px] bg-charcoal/80" />
      </span>
      <span className="text-slate-100">Scoil3</span>
    </div>
  );
}

export default function Nav() {
  const { lang, setLang, t } = useI18n();
  const { me } = useBilling();
  const [open, setOpen] = useState(false);
  const location = useLocation();

  // A route change should always close the mobile sheet.
  useEffect(() => setOpen(false), [location.pathname]);

  return (
    <nav className="fixed inset-x-0 top-0 z-40 border-b border-white/[.06] bg-charcoal/80 backdrop-blur-xl">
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
            {t("提示词建场")} <ArrowUpRight size={14} />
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
        <div className="border-t border-white/[.06] bg-charcoal/95 px-5 py-4 backdrop-blur-xl lg:hidden">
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
            {t("提示词建场")} <ArrowUpRight size={15} />
          </Link>
        </div>
      )}
    </nav>
  );
}
