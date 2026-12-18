import { useCallback, useEffect, useMemo, useState } from "react";
import { Link } from "react-router-dom";
import {
  ArrowLeft,
  Check,
  Eye,
  EyeOff,
  Image as ImageIcon,
  Loader2,
  Lock,
  LogOut,
  Plus,
  RefreshCw,
  Save,
  Star,
  Trash2,
  Wallet,
} from "lucide-react";

/* ---------- types & helpers ---------- */

interface Plan {
  id: string;
  name: string;
  credits: number;
  amount_cents: number;
  note: string;
  highlight: boolean;
}

interface QualityTier {
  label: string;
  hint: string;
  note: string;
  steps: Record<string, number>;
  decimate: number;
  texture: number;
  normal: number;
  remesh: number;
  ao: number;
  upsample: number;
}

type QualityMap = Record<string, QualityTier>;

interface AdminJob {
  id: string;
  request_key: string;
  status: string;
  created: number;
  updated?: number;
  tags: string;
  featured: boolean;
  hidden: boolean;
  kind: string;
  error?: string | null;
  result?: string | null;
}

interface Overview {
  jobs: Record<string, number>;
  users: number;
  orders: { paid: number; revenue_cents: number; pending: number };
  credits_issued: number;
  provider: string;
  plans: Plan[];
  quality: QualityMap;
  site: { trial_credits: number };
}

const KIND_LABELS: Record<string, string> = {
  "pixal-v1": "单图生成",
  "pixal-mv-v1": "多视图",
  "pixal-auto-v1": "自动转面图",
  "mvs-v1": "多视角重建",
  "rig-v1": "骨骼绑定",
  triposr: "TripoSR",
  "triposr-v1": "TripoSR",
};

const STATUS_LABELS: Record<string, string> = {
  completed: "已完成",
  running: "运行中",
  queued: "排队中",
  failed: "失败",
  canceled: "已取消",
};

const STEP_FIELDS: { key: string; label: string }[] = [
  { key: "3", label: "形状采样 · 阶段 1（节点 3）" },
  { key: "18", label: "形状采样 · 阶段 2（节点 18）" },
  { key: "23", label: "形状采样 · 阶段 3（节点 23）" },
  { key: "12", label: "贴图采样步数（节点 12）" },
];

const NUMBER_FIELDS: { key: keyof QualityTier; label: string; min: number; max: number; step?: number; unit?: string }[] = [
  { key: "decimate", label: "目标面数", min: 20000, max: 2000000, step: 10000 },
  { key: "texture", label: "基础色贴图分辨率", min: 256, max: 16384, unit: "px" },
  { key: "normal", label: "法线贴图分辨率", min: 256, max: 16384, unit: "px" },
  { key: "ao", label: "AO 贴图分辨率", min: 256, max: 16384, unit: "px" },
  { key: "remesh", label: "重拓扑精度（法线/AO 源网格）", min: 256, max: 2048 },
];

async function af<T>(path: string, init?: RequestInit): Promise<T> {
  const headers = new Headers(init?.headers);
  if (init?.body && !headers.has("Content-Type")) {
    headers.set("Content-Type", "application/json");
  }
  const res = await fetch(path, { credentials: "include", ...init, headers });
  if (!res.ok) {
    let detail = res.statusText;
    try {
      const body = await res.json();
      detail = typeof body.detail === "string" ? body.detail : JSON.stringify(body.detail ?? body);
    } catch {
      /* keep statusText */
    }
    throw new Error(detail);
  }
  return (await res.json()) as T;
}

function yuan(cents: number): string {
  return (cents / 100).toFixed(2);
}

function parseYuan(text: string): number | null {
  const value = Number(text);
  if (!Number.isFinite(value) || value < 0) return null;
  return Math.round(value * 100);
}

function fmtTime(seconds: number): string {
  if (!seconds) return "—";
  const d = new Date(seconds * 1000);
  const pad = (n: number) => String(n).padStart(2, "0");
  return `${d.getMonth() + 1}-${pad(d.getDate())} ${pad(d.getHours())}:${pad(d.getMinutes())}`;
}

function jobQuality(job: AdminJob): string {
  if (!job.result) return "";
  try {
    const data = JSON.parse(job.result) as { pixal?: { quality?: string } };
    return data?.pixal?.quality ?? "";
  } catch {
    return "";
  }
}

/* ---------- small UI ---------- */

function Card({ children, className = "" }: { children: React.ReactNode; className?: string }) {
  return (
    <div className={`rounded-2xl border border-white/[.08] bg-white/[.02] p-5 ${className}`}>
      {children}
    </div>
  );
}

function Field({
  label,
  children,
  hint,
}: {
  label: string;
  children: React.ReactNode;
  hint?: string;
}) {
  return (
    <label className="block">
      <span className="text-[11px] font-medium text-slate-400">{label}</span>
      <div className="mt-1">{children}</div>
      {hint && <span className="mt-1 block text-[10px] text-slate-500">{hint}</span>}
    </label>
  );
}

const inputCls =
  "w-full rounded-lg border border-white/10 bg-black/30 px-3 py-1.5 text-sm text-slate-100 outline-none transition focus:border-accent/60";

function SaveButton({
  busy,
  saved,
  onClick,
  label = "保存",
}: {
  busy: boolean;
  saved: boolean;
  onClick: () => void;
  label?: string;
}) {
  return (
    <button
      type="button"
      onClick={onClick}
      disabled={busy}
      className="inline-flex items-center gap-1.5 rounded-lg accent-gradient px-4 py-2 text-sm font-semibold text-white transition hover:brightness-110 disabled:opacity-50"
    >
      {busy ? (
        <Loader2 size={14} className="animate-spin" />
      ) : saved ? (
        <Check size={14} />
      ) : (
        <Save size={14} />
      )}
      {saved ? "已保存" : busy ? "保存中…" : label}
    </button>
  );
}

/* ---------- login ---------- */

function Login({ onDone }: { onDone: () => void }) {
  const [password, setPassword] = useState("");
  const [error, setError] = useState("");
  const [busy, setBusy] = useState(false);
  const [configured, setConfigured] = useState(true);

  useEffect(() => {
    af<{ ok: boolean; configured?: boolean }>("/api/admin/me")
      .then((data) => setConfigured(data.configured !== false))
      .catch(() => setConfigured(true));
  }, []);

  async function submit() {
    setBusy(true);
    setError("");
    try {
      await af("/api/admin/login", {
        method: "POST",
        body: JSON.stringify({ password }),
      });
      onDone();
    } catch (err) {
      setError((err as Error).message);
    } finally {
      setBusy(false);
    }
  }

  return (
    <div className="min-h-screen bg-[#0b0e14] grid place-items-center px-4 text-slate-200">
      <div className="w-full max-w-sm">
        <div className="mb-6 text-center">
          <div className="mx-auto mb-3 grid h-11 w-11 place-items-center rounded-2xl bg-white/[.05] text-accent">
            <Lock size={18} />
          </div>
          <h1 className="text-xl font-bold">Scoil3 管理后台</h1>
          <p className="mt-1 text-xs text-slate-500">管理套餐价格、制图质量与画廊展示</p>
        </div>
        <Card>
          {!configured && (
            <p className="mb-3 rounded-lg border border-amber-400/20 bg-amber-400/10 px-3 py-2 text-xs text-amber-200">
              后台密码尚未配置，请在服务器环境变量中设置 SF_ADMIN_PASSWORD。
            </p>
          )}
          <form
            onSubmit={(e) => {
              e.preventDefault();
              void submit();
            }}
            className="space-y-3"
          >
            <Field label="管理密码">
              <input
                type="password"
                value={password}
                onChange={(e) => setPassword(e.target.value)}
                autoFocus
                className={inputCls}
                placeholder="输入后台密码"
              />
            </Field>
            {error && <p className="text-xs text-rose-300">{error}</p>}
            <button
              type="submit"
              disabled={busy || !password}
              className="flex w-full items-center justify-center gap-2 rounded-lg accent-gradient px-4 py-2 text-sm font-semibold text-white transition hover:brightness-110 disabled:opacity-50"
            >
              {busy && <Loader2 size={14} className="animate-spin" />}
              登录
            </button>
          </form>
        </Card>
        <div className="mt-5 text-center">
          <Link to="/" className="text-xs text-slate-500 hover:text-slate-300">
            ← 返回首页
          </Link>
        </div>
      </div>
    </div>
  );
}

/* ---------- sections ---------- */

function OverviewSection({ data }: { data: Overview }) {
  const jobs = data.jobs;
  const completed = jobs.completed ?? 0;
  const running = (jobs.running ?? 0) + (jobs.queued ?? 0);
  const failed = jobs.failed ?? 0;
  const stats: { label: string; value: string; hint?: string }[] = [
    { label: "已完成模型", value: String(completed), hint: `失败 ${failed} · 进行中/排队 ${running}` },
    { label: "注册用户", value: String(data.users) },
    {
      label: "已支付订单",
      value: String(data.orders.paid),
      hint: `待支付 ${data.orders.pending} 笔`,
    },
    {
      label: "累计收入",
      value: `¥${yuan(data.orders.revenue_cents)}`,
      hint: `支付通道：${data.provider}`,
    },
    { label: "累计发放额度", value: String(data.credits_issued) },
  ];
  return (
    <div className="grid gap-3 sm:grid-cols-2 lg:grid-cols-5">
      {stats.map((s) => (
        <Card key={s.label}>
          <p className="text-[11px] text-slate-500">{s.label}</p>
          <p className="mt-1.5 text-2xl font-bold text-slate-100">{s.value}</p>
          {s.hint && <p className="mt-1 text-[11px] text-slate-500">{s.hint}</p>}
        </Card>
      ))}
    </div>
  );
}

function PlansSection({ initial }: { initial: Plan[] }) {
  const [plans, setPlans] = useState<Plan[]>(initial);
  const [prices, setPrices] = useState<Record<string, string>>(() =>
    Object.fromEntries(initial.map((p) => [p.id, yuan(p.amount_cents)])),
  );
  const [busy, setBusy] = useState(false);
  const [saved, setSaved] = useState(false);
  const [error, setError] = useState("");

  useEffect(() => {
    setPlans(initial);
    setPrices(Object.fromEntries(initial.map((p) => [p.id, yuan(p.amount_cents)])));
  }, [initial]);

  function update(index: number, patch: Partial<Plan>) {
    setPlans((prev) => prev.map((p, i) => (i === index ? { ...p, ...patch } : p)));
    setSaved(false);
  }

  function updatePrice(id: string, value: string) {
    setPrices((prev) => ({ ...prev, [id]: value }));
    setSaved(false);
  }

  function addPlan() {
    const id = `plan${plans.length + 1}`;
    setPlans((prev) => [
      ...prev,
      { id, name: "新套餐", credits: 1, amount_cents: 100, note: "", highlight: false },
    ]);
    setPrices((prev) => ({ ...prev, [id]: "1.00" }));
    setSaved(false);
  }

  function removePlan(index: number) {
    setPlans((prev) => prev.filter((_, i) => i !== index));
    setSaved(false);
  }

  async function save() {
    setError("");
    const payload: Plan[] = [];
    for (const plan of plans) {
      const cents = parseYuan(prices[plan.id] ?? "");
      if (cents === null) {
        setError(`套餐「${plan.name || plan.id}」的价格格式不正确。`);
        return;
      }
      payload.push({ ...plan, amount_cents: cents });
    }
    setBusy(true);
    try {
      const res = await af<{ plans: Plan[] }>("/api/admin/plans", {
        method: "PUT",
        body: JSON.stringify({ plans: payload }),
      });
      setPlans(res.plans);
      setPrices(Object.fromEntries(res.plans.map((p) => [p.id, yuan(p.amount_cents)])));
      setSaved(true);
    } catch (err) {
      setError((err as Error).message);
    } finally {
      setBusy(false);
    }
  }

  return (
    <div className="space-y-4">
      <div className="flex flex-wrap items-center justify-between gap-3">
        <div>
          <h2 className="text-base font-semibold text-slate-100">充值套餐与价格</h2>
          <p className="mt-0.5 text-xs text-slate-500">
            修改后立即对定价页和新订单生效；已创建的订单保持原价。
          </p>
        </div>
        <div className="flex items-center gap-2">
          <button
            type="button"
            onClick={addPlan}
            className="inline-flex items-center gap-1.5 rounded-lg border border-white/10 px-3 py-2 text-xs text-slate-300 hover:bg-white/5"
          >
            <Plus size={13} /> 新增套餐
          </button>
          <SaveButton busy={busy} saved={saved} onClick={() => void save()} />
        </div>
      </div>

      {error && (
        <p className="rounded-lg border border-rose-400/20 bg-rose-400/10 px-3 py-2 text-xs text-rose-200">
          {error}
        </p>
      )}

      <div className="grid gap-3 lg:grid-cols-3">
        {plans.map((plan, index) => {
          const cents = parseYuan(prices[plan.id] ?? "");
          const unit = cents && plan.credits > 0 ? `¥${(cents / plan.credits / 100).toFixed(2)} / 次` : "";
          return (
            <Card key={`${plan.id}-${index}`} className="space-y-3">
              <div className="flex items-center justify-between">
                <span className="inline-flex items-center gap-1.5 text-sm font-semibold text-slate-100">
                  <Wallet size={14} className="text-accent" />
                  {plan.name || "未命名套餐"}
                </span>
                <button
                  type="button"
                  onClick={() => removePlan(index)}
                  className="rounded p-1 text-slate-500 hover:bg-white/5 hover:text-rose-300"
                  title="删除套餐"
                >
                  <Trash2 size={14} />
                </button>
              </div>
              <div className="grid grid-cols-2 gap-2">
                <Field label="套餐 ID">
                  <input
                    value={plan.id}
                    onChange={(e) => update(index, { id: e.target.value.toLowerCase() })}
                    className={inputCls}
                  />
                </Field>
                <Field label="名称">
                  <input
                    value={plan.name}
                    onChange={(e) => update(index, { name: e.target.value })}
                    className={inputCls}
                  />
                </Field>
                <Field label="额度（次数）">
                  <input
                    type="number"
                    min={1}
                    value={plan.credits}
                    onChange={(e) => update(index, { credits: Number(e.target.value) || 0 })}
                    className={inputCls}
                  />
                </Field>
                <Field label="价格（元）" hint={unit}>
                  <input
                    type="number"
                    min={0}
                    step="0.01"
                    value={prices[plan.id] ?? ""}
                    onChange={(e) => updatePrice(plan.id, e.target.value)}
                    className={inputCls}
                  />
                </Field>
              </div>
              <Field label="说明">
                <input
                  value={plan.note}
                  onChange={(e) => update(index, { note: e.target.value })}
                  className={inputCls}
                  placeholder="显示在价格卡片上的说明"
                />
              </Field>
              <label className="flex items-center gap-2 text-xs text-slate-300">
                <input
                  type="checkbox"
                  checked={plan.highlight}
                  onChange={(e) => update(index, { highlight: e.target.checked })}
                />
                推荐高亮（高亮边框）
              </label>
            </Card>
          );
        })}
      </div>
    </div>
  );
}

function QualitySection({ initial }: { initial: QualityMap }) {
  const [quality, setQuality] = useState<QualityMap>(initial);
  const [busy, setBusy] = useState(false);
  const [saved, setSaved] = useState(false);
  const [error, setError] = useState("");
  const tiers = useMemo(() => Object.keys(initial), [initial]);

  useEffect(() => {
    setQuality(initial);
  }, [initial]);

  function updateTier(tier: string, patch: Partial<QualityTier>) {
    setQuality((prev) => ({ ...prev, [tier]: { ...prev[tier], ...patch } }));
    setSaved(false);
  }

  function updateSteps(tier: string, node: string, value: number) {
    setQuality((prev) => ({
      ...prev,
      [tier]: { ...prev[tier], steps: { ...prev[tier].steps, [node]: value } },
    }));
    setSaved(false);
  }

  async function save() {
    setError("");
    setBusy(true);
    try {
      const res = await af<{ quality: QualityMap }>("/api/admin/quality", {
        method: "PUT",
        body: JSON.stringify({ quality }),
      });
      setQuality(res.quality);
      setSaved(true);
    } catch (err) {
      setError((err as Error).message);
    } finally {
      setBusy(false);
    }
  }

  return (
    <div className="space-y-4">
      <div className="flex flex-wrap items-center justify-between gap-3">
        <div>
          <h2 className="text-base font-semibold text-slate-100">制图质量配置</h2>
          <p className="mt-0.5 text-xs text-slate-500">
            只影响之后新提交的任务。显卡为 10GB 显存：体素 2048 时法线贴图建议不超过 4096，否则可能显存不足。
          </p>
        </div>
        <SaveButton busy={busy} saved={saved} onClick={() => void save()} />
      </div>

      {error && (
        <p className="rounded-lg border border-rose-400/20 bg-rose-400/10 px-3 py-2 text-xs text-rose-200">
          {error}
        </p>
      )}

      <div className="space-y-4">
        {tiers.map((tier) => {
          const data = quality[tier];
          if (!data) return null;
          return (
            <Card key={tier} className="space-y-3">
              <div className="flex items-center gap-2">
                <span className="rounded bg-accent/15 px-2 py-0.5 text-[11px] font-mono text-accent">
                  {tier}
                </span>
                <input
                  value={data.label}
                  onChange={(e) => updateTier(tier, { label: e.target.value })}
                  className="w-28 rounded-lg border border-white/10 bg-black/30 px-2 py-1 text-sm text-slate-100 outline-none focus:border-accent/60"
                />
                <input
                  value={data.note}
                  onChange={(e) => updateTier(tier, { note: e.target.value })}
                  className="w-28 rounded-lg border border-white/10 bg-black/30 px-2 py-1 text-xs text-slate-300 outline-none focus:border-accent/60"
                  placeholder="标签，如 推荐"
                />
                <input
                  value={data.hint}
                  onChange={(e) => updateTier(tier, { hint: e.target.value })}
                  className="flex-1 rounded-lg border border-white/10 bg-black/30 px-2 py-1 text-xs text-slate-300 outline-none focus:border-accent/60"
                  placeholder="前端显示的提示文字"
                />
              </div>

              <div className="grid gap-2 sm:grid-cols-2 lg:grid-cols-4">
                {STEP_FIELDS.map((field) => (
                  <Field key={field.key} label={field.label}>
                    <input
                      type="number"
                      min={1}
                      max={64}
                      value={data.steps[field.key] ?? 0}
                      onChange={(e) => updateSteps(tier, field.key, Number(e.target.value) || 0)}
                      className={inputCls}
                    />
                  </Field>
                ))}
              </div>

              <div className="grid gap-2 sm:grid-cols-2 lg:grid-cols-5">
                {NUMBER_FIELDS.map((field) => (
                  <Field key={field.key} label={`${field.label}${field.unit ? `（${field.unit}）` : ""}`}>
                    <input
                      type="number"
                      min={field.min}
                      max={field.max}
                      step={field.step ?? 1}
                      value={data[field.key] as number}
                      onChange={(e) =>
                        updateTier(tier, { [field.key]: Number(e.target.value) || 0 } as Partial<QualityTier>)
                      }
                      className={inputCls}
                    />
                  </Field>
                ))}
                <Field label="体素上采样分辨率" hint="1024–2048，步进 128">
                  <select
                    value={data.upsample}
                    onChange={(e) => updateTier(tier, { upsample: Number(e.target.value) })}
                    className={inputCls}
                  >
                    {[1024, 1152, 1280, 1408, 1536, 1664, 1792, 1920, 2048].map((v) => (
                      <option key={v} value={v}>
                        {v}
                      </option>
                    ))}
                  </select>
                </Field>
              </div>
            </Card>
          );
        })}
      </div>
    </div>
  );
}

function GallerySection() {
  const [jobs, setJobs] = useState<AdminJob[]>([]);
  const [loading, setLoading] = useState(true);
  const [busyId, setBusyId] = useState("");
  const [error, setError] = useState("");
  const [filter, setFilter] = useState<"all" | "completed" | "featured" | "hidden">("all");

  const load = useCallback(async () => {
    setLoading(true);
    setError("");
    try {
      const res = await af<{ jobs: AdminJob[] }>("/api/admin/jobs?limit=300");
      setJobs(res.jobs);
    } catch (err) {
      setError((err as Error).message);
    } finally {
      setLoading(false);
    }
  }, []);

  useEffect(() => {
    void load();
  }, [load]);

  async function patchJob(job: AdminJob, patch: { hidden?: boolean; featured?: boolean }) {
    setBusyId(job.id);
    setError("");
    try {
      const updated = await af<AdminJob>(`/api/admin/jobs/${job.id}`, {
        method: "PATCH",
        body: JSON.stringify(patch),
      });
      setJobs((prev) => prev.map((j) => (j.id === job.id ? updated : j)));
    } catch (err) {
      setError((err as Error).message);
    } finally {
      setBusyId("");
    }
  }

  async function deleteJob(job: AdminJob) {
    if (!window.confirm(`确定删除作品 ${job.id.slice(0, 8)}…？删除后将从画廊和首页移除，并清理模型文件，无法恢复。`)) {
      return;
    }
    setBusyId(job.id);
    setError("");
    try {
      await af(`/api/admin/jobs/${job.id}`, { method: "DELETE" });
      setJobs((prev) => prev.filter((j) => j.id !== job.id));
    } catch (err) {
      setError((err as Error).message);
    } finally {
      setBusyId("");
    }
  }

  const shown = jobs.filter((job) => {
    if (filter === "completed") return job.status === "completed";
    if (filter === "featured") return job.featured;
    if (filter === "hidden") return job.hidden;
    return true;
  });

  const filters: { id: typeof filter; label: string }[] = [
    { id: "all", label: `全部 ${jobs.length}` },
    { id: "completed", label: "已完成" },
    { id: "featured", label: `精选 ${jobs.filter((j) => j.featured).length}` },
    { id: "hidden", label: `已隐藏 ${jobs.filter((j) => j.hidden).length}` },
  ];

  return (
    <div className="space-y-4">
      <div className="flex flex-wrap items-center justify-between gap-3">
        <div>
          <h2 className="text-base font-semibold text-slate-100">画廊与作品管理</h2>
          <p className="mt-0.5 text-xs text-slate-500">
            「精选」作品会排在首页和画廊前面；「隐藏」后不在公开页面展示，但仍可通过链接访问；删除会同时清理模型源文件。
          </p>
        </div>
        <button
          type="button"
          onClick={() => void load()}
          className="inline-flex items-center gap-1.5 rounded-lg border border-white/10 px-3 py-2 text-xs text-slate-300 hover:bg-white/5"
        >
          <RefreshCw size={13} className={loading ? "animate-spin" : ""} /> 刷新
        </button>
      </div>

      <div className="flex flex-wrap gap-1.5">
        {filters.map((f) => (
          <button
            key={f.id}
            type="button"
            onClick={() => setFilter(f.id)}
            className={`rounded-lg px-3 py-1.5 text-xs transition ${
              filter === f.id
                ? "bg-accent/15 text-accent"
                : "bg-white/[.03] text-slate-400 hover:bg-white/[.06]"
            }`}
          >
            {f.label}
          </button>
        ))}
      </div>

      {error && (
        <p className="rounded-lg border border-rose-400/20 bg-rose-400/10 px-3 py-2 text-xs text-rose-200">
          {error}
        </p>
      )}

      {loading && jobs.length === 0 ? (
        <div className="grid place-items-center py-16 text-slate-500">
          <Loader2 size={20} className="animate-spin" />
        </div>
      ) : shown.length === 0 ? (
        <Card className="text-center text-sm text-slate-500">暂无符合条件的作品</Card>
      ) : (
        <div className="grid gap-3 sm:grid-cols-2 lg:grid-cols-3 xl:grid-cols-4">
          {shown.map((job) => {
            const quality = jobQuality(job);
            const busy = busyId === job.id;
            return (
              <Card key={job.id} className="space-y-2.5 !p-3">
                <div className="relative aspect-[4/3] overflow-hidden rounded-xl bg-black/40">
                  {job.status === "completed" ? (
                    <img
                      src={`/api/jobs/${job.id}/mesh.png`}
                      alt={`任务 ${job.id.slice(0, 8)} 模型缩略图`}
                      loading="lazy"
                      decoding="async"
                      className={`h-full w-full object-cover ${job.hidden ? "opacity-40" : ""}`}
                    />
                  ) : (
                    <div className="grid h-full place-items-center text-slate-600">
                      <ImageIcon size={22} />
                    </div>
                  )}
                  <div className="absolute left-2 top-2 flex flex-wrap gap-1">
                    {job.featured && (
                      <span className="rounded bg-amber-400/90 px-1.5 py-0.5 text-[10px] font-medium text-black">
                        精选
                      </span>
                    )}
                    {job.hidden && (
                      <span className="rounded bg-slate-700/90 px-1.5 py-0.5 text-[10px] text-slate-200">
                        已隐藏
                      </span>
                    )}
                    {quality && (
                      <span className="rounded bg-black/60 px-1.5 py-0.5 text-[10px] text-slate-200">
                        {quality}
                      </span>
                    )}
                  </div>
                  <span
                    className={`absolute right-2 top-2 rounded px-1.5 py-0.5 text-[10px] ${
                      job.status === "completed"
                        ? "bg-emerald-500/20 text-emerald-200"
                        : job.status === "failed"
                          ? "bg-rose-500/20 text-rose-200"
                          : "bg-sky-500/20 text-sky-200"
                    }`}
                  >
                    {STATUS_LABELS[job.status] ?? job.status}
                  </span>
                </div>

                <div className="space-y-0.5">
                  <div className="flex items-center justify-between gap-2">
                    <span className="text-xs font-medium text-slate-200">
                      {KIND_LABELS[job.kind] ?? job.kind}
                    </span>
                    <span className="text-[10px] text-slate-500">{fmtTime(job.created)}</span>
                  </div>
                  <p className="truncate font-mono text-[10px] text-slate-500">{job.id}</p>
                </div>

                <div className="flex items-center gap-1.5">
                  <button
                    type="button"
                    disabled={busy}
                    onClick={() => void patchJob(job, { featured: !job.featured })}
                    className={`inline-flex flex-1 items-center justify-center gap-1 rounded-lg px-2 py-1.5 text-[11px] transition disabled:opacity-50 ${
                      job.featured
                        ? "bg-amber-400/15 text-amber-200"
                        : "bg-white/[.04] text-slate-400 hover:bg-white/[.08]"
                    }`}
                  >
                    <Star size={12} className={job.featured ? "fill-current" : ""} />
                    {job.featured ? "取消精选" : "设为精选"}
                  </button>
                  <button
                    type="button"
                    disabled={busy}
                    onClick={() => void patchJob(job, { hidden: !job.hidden })}
                    className="inline-flex flex-1 items-center justify-center gap-1 rounded-lg bg-white/[.04] px-2 py-1.5 text-[11px] text-slate-400 transition hover:bg-white/[.08] disabled:opacity-50"
                  >
                    {job.hidden ? <Eye size={12} /> : <EyeOff size={12} />}
                    {job.hidden ? "取消隐藏" : "隐藏"}
                  </button>
                  <button
                    type="button"
                    disabled={busy || job.status === "running" || job.status === "queued"}
                    onClick={() => void deleteJob(job)}
                    className="inline-flex items-center gap-1 rounded-lg bg-white/[.04] px-2 py-1.5 text-[11px] text-slate-400 transition hover:bg-rose-500/15 hover:text-rose-300 disabled:opacity-40"
                    title="从画廊和磁盘删除"
                  >
                    <Trash2 size={12} /> 删除
                  </button>
                </div>
              </Card>
            );
          })}
        </div>
      )}
    </div>
  );
}

function SiteSection({ initial }: { initial: { trial_credits: number } }) {
  const [trialCredits, setTrialCredits] = useState(initial.trial_credits);
  const [busy, setBusy] = useState(false);
  const [saved, setSaved] = useState(false);
  const [error, setError] = useState("");

  useEffect(() => {
    setTrialCredits(initial.trial_credits);
  }, [initial]);

  async function save() {
    setError("");
    setBusy(true);
    try {
      const res = await af<{ site: { trial_credits: number } }>("/api/admin/site", {
        method: "PUT",
        body: JSON.stringify({ site: { trial_credits: Number(trialCredits) } }),
      });
      setTrialCredits(res.site.trial_credits);
      setSaved(true);
    } catch (err) {
      setError((err as Error).message);
    } finally {
      setBusy(false);
    }
  }

  return (
    <div className="space-y-4">
      <div className="flex flex-wrap items-center justify-between gap-3">
        <div>
          <h2 className="text-base font-semibold text-slate-100">站点设置</h2>
          <p className="mt-0.5 text-xs text-slate-500">面向所有用户的通用参数。</p>
        </div>
        <SaveButton busy={busy} saved={saved} onClick={() => void save()} />
      </div>
      {error && (
        <p className="rounded-lg border border-rose-400/20 bg-rose-400/10 px-3 py-2 text-xs text-rose-200">
          {error}
        </p>
      )}
      <Card className="max-w-md space-y-3">
        <Field
          label="新用户注册赠送额度（次）"
          hint="0 表示不赠送；已领取过的账号不会重复发放。"
        >
          <input
            type="number"
            min={0}
            max={50}
            value={trialCredits}
            onChange={(e) => {
              setTrialCredits(Number(e.target.value) || 0);
              setSaved(false);
            }}
            className={inputCls}
          />
        </Field>
      </Card>
    </div>
  );
}

/* ---------- main ---------- */

type TabId = "overview" | "plans" | "quality" | "gallery" | "site";

const TABS: { id: TabId; label: string }[] = [
  { id: "overview", label: "概览" },
  { id: "plans", label: "套餐价格" },
  { id: "quality", label: "制图质量" },
  { id: "gallery", label: "画廊管理" },
  { id: "site", label: "站点设置" },
];

export default function Admin() {
  const [authed, setAuthed] = useState<boolean | null>(null);
  const [tab, setTab] = useState<TabId>("overview");
  const [overview, setOverview] = useState<Overview | null>(null);
  const [error, setError] = useState("");

  const loadOverview = useCallback(async () => {
    setError("");
    try {
      const data = await af<Overview>("/api/admin/overview");
      setOverview(data);
    } catch (err) {
      const message = (err as Error).message;
      if (message.includes("401") || message.includes("登录")) {
        setAuthed(false);
      } else {
        setError(message);
      }
    }
  }, []);

  useEffect(() => {
    af<{ ok: boolean }>("/api/admin/me")
      .then(() => {
        setAuthed(true);
        return loadOverview();
      })
      .catch(() => setAuthed(false));
  }, [loadOverview]);

  async function logout() {
    try {
      await af("/api/admin/logout", { method: "POST" });
    } catch {
      /* ignore */
    }
    setAuthed(false);
    setOverview(null);
  }

  if (authed === null) {
    return (
      <div className="min-h-screen bg-[#0b0e14] grid place-items-center text-slate-500">
        <Loader2 size={20} className="animate-spin" />
      </div>
    );
  }
  if (!authed) {
    return (
      <Login
        onDone={() => {
          setAuthed(true);
          void loadOverview();
        }}
      />
    );
  }

  return (
    <div className="min-h-screen bg-[#0b0e14] text-slate-200">
      <header className="sticky top-0 z-20 border-b border-white/[.06] bg-[#0b0e14]/90 backdrop-blur">
        <div className="mx-auto flex max-w-6xl items-center justify-between px-4 py-3">
          <div className="flex items-center gap-3">
            <Link to="/" className="text-slate-400 hover:text-slate-200" title="返回首页">
              <ArrowLeft size={16} />
            </Link>
            <h1 className="text-sm font-bold">Scoil3 管理后台</h1>
          </div>
          <button
            type="button"
            onClick={() => void logout()}
            className="inline-flex items-center gap-1.5 rounded-lg border border-white/10 px-2.5 py-1.5 text-xs text-slate-400 hover:bg-white/5 hover:text-slate-200"
          >
            <LogOut size={13} /> 退出
          </button>
        </div>
        <div className="mx-auto flex max-w-6xl gap-1 overflow-x-auto px-4 pb-2">
          {TABS.map((item) => (
            <button
              key={item.id}
              type="button"
              onClick={() => setTab(item.id)}
              className={`whitespace-nowrap rounded-lg px-3 py-1.5 text-xs font-medium transition ${
                tab === item.id
                  ? "bg-accent/15 text-accent"
                  : "text-slate-400 hover:bg-white/5 hover:text-slate-200"
              }`}
            >
              {item.label}
            </button>
          ))}
        </div>
      </header>

      <main className="mx-auto max-w-6xl space-y-5 px-4 py-6">
        {error && (
          <p className="rounded-lg border border-rose-400/20 bg-rose-400/10 px-3 py-2 text-xs text-rose-200">
            {error}
          </p>
        )}
        {!overview ? (
          <div className="grid place-items-center py-20 text-slate-500">
            <Loader2 size={20} className="animate-spin" />
          </div>
        ) : tab === "overview" ? (
          <OverviewSection data={overview} />
        ) : tab === "plans" ? (
          <PlansSection initial={overview.plans} />
        ) : tab === "quality" ? (
          <QualitySection initial={overview.quality} />
        ) : tab === "gallery" ? (
          <GallerySection />
        ) : (
          <SiteSection initial={overview.site} />
        )}
      </main>
    </div>
  );
}
