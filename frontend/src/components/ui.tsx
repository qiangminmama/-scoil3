import { ReactNode } from "react";

type Tone = "slate" | "sky" | "violet" | "emerald" | "amber" | "rose";

const TONE: Record<Tone, string> = {
  slate: "border-white/10 bg-white/[.04] text-slate-300",
  sky: "border-sky-400/25 bg-sky-400/10 text-sky-200",
  violet: "border-accent/30 bg-accent/10 text-indigo-200",
  emerald: "border-emerald-400/25 bg-emerald-400/10 text-emerald-200",
  amber: "border-amber-400/30 bg-amber-400/10 text-amber-100",
  rose: "border-rose-400/25 bg-rose-400/10 text-rose-200",
};

export function Badge({
  children,
  tone = "slate",
  className = "",
}: {
  children: ReactNode;
  tone?: Tone;
  className?: string;
}) {
  return (
    <span
      className={`inline-flex items-center gap-1 rounded-full border px-2.5 py-0.5 text-[11px] font-medium ${TONE[tone]} ${className}`}
    >
      {children}
    </span>
  );
}

export function Panel({
  children,
  className = "",
}: {
  children: ReactNode;
  className?: string;
}) {
  return <section className={`panel ${className}`}>{children}</section>;
}

export function PanelHead({
  title,
  aside,
  icon,
}: {
  title: ReactNode;
  aside?: ReactNode;
  icon?: ReactNode;
}) {
  return (
    <header className="panel-head">
      {icon && <span className="text-slate-500">{icon}</span>}
      <h2 className="text-sm font-medium text-slate-200">{title}</h2>
      {aside && <div className="ml-auto flex flex-wrap items-center gap-3 text-xs text-slate-500">{aside}</div>}
    </header>
  );
}

export function Stat({
  label,
  value,
  hint,
}: {
  label: string;
  value: ReactNode;
  hint?: string;
}) {
  return (
    <div className="rounded-xl border border-white/[.06] bg-black/20 px-4 py-3">
      <div className="text-[11px] uppercase tracking-wider text-slate-500">{label}</div>
      <div className="mt-1 text-lg font-semibold num text-slate-100">{value}</div>
      {hint && <div className="mt-0.5 text-[11px] text-slate-600">{hint}</div>}
    </div>
  );
}

export function Progress({
  value,
  tone = "accent",
  animated = false,
}: {
  /** 0–100 */
  value: number;
  tone?: "accent" | "emerald" | "rose";
  animated?: boolean;
}) {
  const fill =
    tone === "emerald" ? "bg-emerald-400" : tone === "rose" ? "bg-rose-400" : "accent-gradient";
  return (
    <div className="h-1.5 w-full overflow-hidden rounded-full bg-white/[.07]">
      <div
        className={`h-full rounded-full ${animated && tone === "accent" ? "stage-bar" : fill}`}
        style={{ width: `${Math.max(0, Math.min(100, value))}%` }}
      />
    </div>
  );
}

export function Empty({ children }: { children: ReactNode }) {
  return (
    <div className="grid place-items-center rounded-2xl border border-dashed border-white/10 px-6 py-14 text-center text-sm text-slate-500">
      {children}
    </div>
  );
}
