import { useEffect, useMemo, useState } from "react";
import { Link } from "react-router-dom";
import {
  AlertTriangle,
  Box,
  ChevronDown,
  Download,
  ExternalLink,
  ImageIcon,
  ListFilter,
  Loader2,
  RefreshCw,
  Search,
} from "lucide-react";
import { useI18n } from "../i18n";
import Nav from "../components/Nav";
import Footer from "../components/Footer";
import { Badge, Empty, Panel, Progress } from "../components/ui";
import { api, formatJobError, parseProgress, parseResult, type Job, type JobProgress, type JobStatus } from "../api";

const KIND_LABEL: Record<string, string> = {
  "mvs-v1": "照片重建",
  "seva-v1": "单图生成（SEVA）",
  "pixal-v1": "单图生成（Pixal3D）",
  "pixal-mv-v1": "多视图生成（Pixal3D MV）",
  "pixal-auto-v1": "自动转面图生成（SEVA + Pixal3D MV）",
  "triposr-v1": "单图生成",
  "mvs-local-v1": "本地重建",
};

const STAGE_ORDER = [
  "features",
  "matching",
  "mapping",
  "undistort",
  "interface",
  "densify",
  "reconstruct",
  "refine",
  "texture",
  "postprocess",
];

const STAGE_LABEL: Record<string, string> = {
  waiting_gpu: "等待 GPU",
  preparing: "准备任务",
  generating: "GPU 生成",
  features: "提取特征",
  matching: "匹配视图",
  mapping: "相机校准",
  undistort: "校正图像",
  interface: "准备 OpenMVS",
  densify: "稠密点云",
  reconstruct: "生成网格",
  refine: "精修网格",
  texture: "烘焙贴图",
  postprocess: "导出 GLB",
  reconnecting: "重连远端",
  completed: "已完成",
  failed: "失败",
};

const FILTERS = ["all", "running", "queued", "completed", "failed"] as const;
type Filter = (typeof FILTERS)[number];

const TONE: Record<JobStatus, "slate" | "sky" | "emerald" | "rose" | "amber"> = {
  queued: "slate",
  running: "sky",
  completed: "emerald",
  failed: "rose",
  canceled: "amber",
};

const STATUS_TEXT: Record<JobStatus, string> = {
  queued: "排队中",
  running: "进行中",
  completed: "已完成",
  failed: "失败",
  canceled: "已取消",
};

function kindOf(job: Job): string {
  return job.request_key.split(":")[0] ?? "—";
}

function timeAgo(unix: number): string {
  const s = Math.max(0, Math.floor(Date.now() / 1000 - unix));
  if (s < 60) return `${s} 秒前`;
  if (s < 3600) return `${Math.floor(s / 60)} 分前`;
  if (s < 86400) return `${Math.floor(s / 3600)} 小时前`;
  return `${Math.floor(s / 86400)} 天前`;
}

function percentOf(job: Job, progress?: JobProgress | null): number {
  if (job.status === "completed") return 100;
  if (job.status === "queued") return 0;
  if (["pixal-v1", "pixal-mv-v1", "pixal-auto-v1"].includes(kindOf(job))) {
    // ComfyUI reports node/step progress; fall back to the coarse stages.
    if (typeof progress?.fraction === "number") return Math.min(99, 16 + progress.fraction * 70);
    if (progress?.stage === "postprocess") return 92;
    if (progress?.stage === "preparing") return 8;
    return 20;
  }
  const stage = progress?.stage;
  const index = stage ? STAGE_ORDER.indexOf(stage) : -1;
  const base = (Math.max(0, index) + (job.status === "running" ? 0.55 : 0)) / STAGE_ORDER.length;
  return job.status === "failed" ? Math.max(5, base * 100) : Math.min(99, base * 100);
}

function JobThumb({ job }: { job: Job }) {
  const [broken, setBroken] = useState(false);
  const src = `/api/jobs/${job.id}/mesh.png`;
  if (job.status === "completed" && !broken) {
    return (
      <img
        src={src}
        alt={`3D 重建任务 ${job.id.slice(0, 8)} 模型预览`}
        loading="lazy"
        decoding="async"
        onError={() => setBroken(true)}
        className="h-full w-full object-cover"
      />
    );
  }
  return (
    <div className="grid h-full w-full place-items-center bg-[radial-gradient(70%_80%_at_50%_30%,rgba(108,140,255,.18),transparent_70%)]">
      {job.status === "running" ? (
        <Loader2 size={20} className="animate-spin text-accent/70" />
      ) : job.status === "failed" ? (
        <AlertTriangle size={20} className="text-rose-400/70" />
      ) : (
        <Box size={20} className="text-slate-700" />
      )}
    </div>
  );
}

function JobCard({
  job,
  open,
  onToggleLog,
  onShowViews,
}: {
  job: Job;
  open: boolean;
  onToggleLog: () => void;
  onShowViews: () => void;
}) {
  const p = parseProgress(job);
  const res = parseResult(job);
  const stage = p?.stage ? (STAGE_LABEL[p.stage] ?? p.stage) : "";
  const percent = percentOf(job, p);
  const triangles = res?.geometryReport?.triangles;
  const elapsed = p?.elapsedSeconds ? `${Math.floor(p.elapsedSeconds / 60)}m${p.elapsedSeconds % 60}s` : "";

  return (
    <Panel className="group overflow-hidden transition-colors hover:border-white/15">
      <div className="flex gap-4 p-4">
        <div className="relative h-[74px] w-[104px] shrink-0 overflow-hidden rounded-lg border border-white/[.08] bg-black/40">
          <JobThumb job={job} />
          <span className="absolute left-1 top-1">
            <Badge tone={TONE[job.status]}>{STATUS_TEXT[job.status]}</Badge>
          </span>
        </div>

        <div className="min-w-0 flex-1">
          <div className="flex items-start justify-between gap-3">
            <div className="min-w-0">
              <div className="flex flex-wrap items-center gap-2">
                <span className="font-mono text-[12px] text-slate-300">{job.id.slice(0, 12)}</span>
                <span className="text-[11px] text-slate-400">{KIND_LABEL[kindOf(job)] ?? kindOf(job)}</span>
              </div>
              <div className="mt-1 flex flex-wrap items-center gap-x-3 gap-y-1 text-[11px] text-slate-400">
                <span>{timeAgo(job.created)}</span>
                {stage && <span className="text-sky-300/90">{stage}</span>}
                {elapsed && <span className="num">{elapsed}</span>}
                {triangles != null && (
                  <span className="num text-slate-400">{(triangles / 1e6).toFixed(2)}M 面</span>
                )}
              </div>
            </div>
            <span className="num shrink-0 text-[11px] text-slate-400">{Math.round(percent)}%</span>
          </div>

          <div className="mt-2.5">
            <Progress
              value={percent}
              tone={job.status === "completed" ? "emerald" : job.status === "failed" ? "rose" : "accent"}
              animated={job.status === "running" || job.status === "queued"}
            />
          </div>
        </div>
      </div>

      {job.status === "failed" && (
        <div className="mx-4 mb-3 flex flex-wrap items-center gap-2">
          <button type="button" onClick={onShowViews} className="btn-ghost !px-3 !py-1.5 text-xs">
            <ImageIcon size={13} /> 查看生成视角
          </button>
          <span className="text-[11px] text-slate-400">
            失败时也保留模型生成的图，方便判断是素材角度、配准还是算力问题。
          </span>
        </div>
      )}

      {job.status === "failed" && job.error && (
        <p className="mx-4 mb-3 line-clamp-2 rounded-lg border border-rose-400/20 bg-rose-400/[.06] px-3 py-2 text-[11px] leading-relaxed text-rose-200/85">
          {formatJobError(job.error)}
        </p>
      )}

      <div className="flex flex-wrap items-center gap-x-4 gap-y-2 border-t border-white/[.06] px-4 py-2.5 text-xs">
        {job.status === "completed" && (
          <>
            <Link to={`/embed/${job.id}`} className="inline-flex items-center gap-1 text-sky-300 hover:underline">
              <ExternalLink size={13} /> 3D 预览
            </Link>
            <a
              href={`/api/jobs/${job.id}/export`}
              download
              className="inline-flex items-center gap-1 text-slate-400 transition-colors hover:text-slate-200"
            >
              <Download size={13} /> GLB
            </a>
          </>
        )}
        <Link to={`/generate?job=${job.id}`} className="inline-flex items-center gap-1 text-slate-400 transition-colors hover:text-slate-200">
          <Box size={13} /> {job.status === "running" || job.status === "queued" ? "查看进度" : "详情"}
        </Link>
        {job.status === "completed" && (
          <a
            href={`/api/jobs/${job.id}/mesh.png`}
            target="_blank"
            rel="noreferrer"
            className="inline-flex items-center gap-1 text-slate-400 transition-colors hover:text-slate-300"
          >
            <ImageIcon size={13} /> 贴图
          </a>
        )}
        {p?.logTail && (
          <button type="button" onClick={onToggleLog} className="btn-quiet ml-auto">
            日志 <ChevronDown size={13} className={open ? "rotate-180 transition" : "transition"} />
          </button>
        )}
      </div>

      {open && p?.logTail && (
        <pre className="max-h-56 overflow-auto border-t border-white/[.06] bg-black/50 px-4 py-3 font-mono text-[11px] leading-relaxed text-emerald-200/85">
          {p.logTail}
        </pre>
      )}
    </Panel>
  );
}

function ViewsDialog({ job, onClose }: { job: Job | null; onClose: () => void }) {
  const [views, setViews] = useState<string[] | null>(null);
  const [error, setError] = useState<string | null>(null);

  useEffect(() => {
    if (!job) return;
    setViews(null);
    setError(null);
    api
      .jobViews(job.id)
      .then((result) => setViews(result.views))
      .catch((err) => setError(err instanceof Error ? err.message : String(err)));
  }, [job]);

  if (!job) return null;

  return (
    <div
      className="fixed inset-0 z-50 flex items-center justify-center bg-black/70 p-4 backdrop-blur-sm"
      role="dialog"
      onClick={onClose}
    >
      <div
        className="max-h-[85vh] w-full max-w-5xl overflow-auto rounded-2xl border border-white/12 bg-[rgba(10,16,27,.92)] p-5 shadow-2xl backdrop-blur-2xl"
        onClick={(event) => event.stopPropagation()}
      >
        <div className="mb-3 flex items-start justify-between gap-3">
          <div>
            <h2 className="text-lg font-semibold text-slate-100">生成视角</h2>
            <p className="mt-1 text-xs text-slate-400">
              任务 {job.id.slice(0, 12)} ·{" "}
              {views ? `${views.length} 帧` : error ? "读取失败" : "加载中…"}
            </p>
          </div>
          <button type="button" className="btn-ghost !px-3 !py-1.5 text-xs" onClick={onClose}>
            关闭
          </button>
        </div>

        {job.error && (
          <p className="mb-3 rounded-lg border border-rose-400/20 bg-rose-400/[.06] px-3 py-2 text-[11px] leading-relaxed text-rose-200/85">
            {formatJobError(job.error)}
          </p>
        )}
        {error && <p className="mb-3 text-xs text-rose-300">{error}</p>}
        {views && views.length === 0 && (
          <p className="py-8 text-sm text-slate-400">
            这个任务没有保存生成视角（只有单图生成的任务会保存）。
          </p>
        )}
        {views && views.length > 0 && (
          <div className="grid grid-cols-3 gap-2 sm:grid-cols-4 md:grid-cols-6">
            {views.map((src) => (
              <a
                key={src}
                href={src}
                target="_blank"
                rel="noreferrer"
                className="block overflow-hidden rounded-lg border border-white/10 bg-black/40"
                title={src.split("/").pop()}
              >
                <img
                  src={src}
                  alt={`模型视角图 ${src.split("/").pop() ?? ""}`}
                  loading="lazy"
                  decoding="async"
                  className="h-36 w-full object-cover"
                />
              </a>
            ))}
          </div>
        )}
      </div>
    </div>
  );
}

export default function JobsPage() {
  const { t } = useI18n();
  const [jobs, setJobs] = useState<Job[]>([]);
  const [loading, setLoading] = useState(true);
  const [filter, setFilter] = useState<Filter>("all");
  const [query, setQuery] = useState("");
  const [openLog, setOpenLog] = useState<string | null>(null);
  const [viewsFor, setViewsFor] = useState<Job | null>(null);
  const [workerOnline, setWorkerOnline] = useState<boolean | null>(null);
  const [refreshing, setRefreshing] = useState(false);
  const [nonce, setNonce] = useState(0);

  useEffect(() => {
    let stopped = false;
    const ping = () =>
      api
        .health()
        .then((h) => {
          if (!stopped) setWorkerOnline(Boolean(h.queue_worker?.online));
        })
        .catch(() => {
          if (!stopped) setWorkerOnline(null);
        });
    void ping();
    const timer = window.setInterval(ping, 10000);
    return () => {
      stopped = true;
      window.clearInterval(timer);
    };
  }, []);

  const active = jobs.some((j) => j.status === "running" || j.status === "queued");
  useEffect(() => {
    let stopped = false;
    const load = () =>
      api
        .jobs()
        .then((list) => {
          if (!stopped) setJobs(list);
        })
        .catch(() => undefined)
        .finally(() => {
          if (!stopped) {
            setLoading(false);
            setRefreshing(false);
          }
        });
    load();
    if (!active) return () => { stopped = true; };
    const timer = window.setInterval(load, 4000);
    return () => {
      stopped = true;
      window.clearInterval(timer);
    };
  }, [active, nonce]);

  const counts = useMemo(() => {
    const c: Record<string, number> = { all: jobs.length };
    for (const job of jobs) c[job.status] = (c[job.status] ?? 0) + 1;
    return c;
  }, [jobs]);

  const shown = useMemo(() => {
    const q = query.trim().toLowerCase();
    return jobs
      .filter((job) => filter === "all" || job.status === filter)
      .filter((job) =>
        q
          ? job.id.toLowerCase().includes(q) ||
            (KIND_LABEL[kindOf(job)] ?? "").includes(q) ||
            (job.error ?? "").toLowerCase().includes(q)
          : true,
      );
  }, [jobs, filter, query]);

  return (
    <div className="min-h-screen page-bg text-slate-200">
      <Nav />
      <main id="main">
      <header className="relative overflow-hidden border-b border-white/[.06]">
        <div className="pointer-events-none absolute inset-0 grid-bg" />
        <div className="relative mx-auto max-w-6xl px-5 pb-8 pt-24 md:px-6">
          <p className="eyebrow mb-2">JOBS</p>
          <div className="flex flex-wrap items-end justify-between gap-5">
            <div>
              <h1 className="text-3xl font-black tracking-tight md:text-5xl">{t("任务列表")}</h1>
              <p className="mt-3 max-w-2xl text-sm text-slate-400">
                {t("全部重建任务的实时状态。进行中的任务每 4 秒刷新，点开可看远程执行日志。")}
              </p>
            </div>
            <div className="flex items-center gap-4">
              <span className="inline-flex items-center gap-2 text-[11px] text-slate-400">
                <span className={active ? "dot-live" : "h-2 w-2 rounded-full bg-slate-600"} />
                {active ? "实时刷新中" : "暂无进行中任务"}
              </span>
              <button
                type="button"
                className="btn-ghost !px-3 !py-1.5 text-xs"
                onClick={() => {
                  setRefreshing(true);
                  setNonce((n) => n + 1);
                }}
              >
                <RefreshCw size={13} className={refreshing ? "animate-spin" : ""} /> 刷新
              </button>
            </div>
          </div>

          <div className="mt-6 grid grid-cols-2 gap-2.5 sm:grid-cols-4">
            {[
              { label: "全部", value: counts.all ?? 0, tone: "text-slate-100" },
              { label: "进行中", value: counts.running ?? 0, tone: "text-sky-300" },
              { label: "排队", value: counts.queued ?? 0, tone: "text-slate-300" },
              { label: "已完成", value: counts.completed ?? 0, tone: "text-emerald-300" },
            ].map((tile) => (
              <div key={tile.label} className="panel px-4 py-3">
                <div className={`num text-2xl font-semibold ${tile.tone}`}>{tile.value}</div>
                <div className="mt-0.5 text-[11px] text-slate-400">{tile.label}</div>
              </div>
            ))}
          </div>
        </div>
      </header>

      <div className="mx-auto max-w-6xl px-5 pb-24 pt-6 md:px-6">
        {workerOnline === false && (counts.queued ?? 0) > 0 && (
          <div className="mb-5 flex items-start gap-2.5 rounded-xl border border-amber-400/25 bg-amber-400/[.08] px-4 py-3 text-sm text-amber-100">
            <AlertTriangle size={16} className="mt-0.5 shrink-0" />
            <span>
              队列 Worker 离线：本地 Runner 没在运行，排队的任务不会被执行。启动{" "}
              <code className="font-mono">run_runner_a.cmd</code> 后，任务会在几秒内被领取。
            </span>
          </div>
        )}

        <div className="mb-5 flex flex-wrap items-center gap-2">
          <ListFilter size={16} className="text-slate-400" />
          {FILTERS.map((f) => (
            <button
              key={f}
              type="button"
              onClick={() => setFilter(f)}
              className={`chip ${filter === f ? "chip-on" : ""}`}
            >
              {f === "all"
                ? t("全部")
                : f === "running"
                  ? t("进行中")
                  : f === "queued"
                    ? t("排队中")
                    : f === "completed"
                      ? t("已完成")
                      : t("失败")}
              <span className="num text-slate-400">{counts[f] ?? 0}</span>
            </button>
          ))}
          <label className="ml-auto flex items-center gap-2 rounded-xl border border-white/10 bg-black/25 px-3 py-1.5">
            <Search size={14} className="text-slate-400" />
            <input
              value={query}
              onChange={(event) => setQuery(event.target.value)}
              placeholder="搜索任务号 / 类型 / 错误"
              className="w-52 bg-transparent text-xs text-slate-200 placeholder:text-slate-400 focus:outline-none"
            />
          </label>
        </div>

        {loading ? (
          <div className="flex items-center gap-2 py-16 text-sm text-slate-400">
            <Loader2 size={15} className="animate-spin" /> 连接后端…
          </div>
        ) : shown.length === 0 ? (
          <Empty>
            <div className="flex flex-col items-center gap-2">
              <Box size={24} className="text-slate-400" />
              <p>{query || filter !== "all" ? "没有匹配的任务。" : "还没有任务。去提示词生成或上传照片开始第一单。"}</p>
              <Link to="/generate" className="mt-1 text-sky-300 hover:underline">
                提示词生成 3D →
              </Link>
            </div>
          </Empty>
        ) : (
          <div className="grid gap-3 lg:grid-cols-2">
            {shown.map((job) => (
              <JobCard
                key={job.id}
                job={job}
                open={openLog === job.id}
                onToggleLog={() => setOpenLog((current) => (current === job.id ? null : job.id))}
                onShowViews={() => setViewsFor(job)}
              />
            ))}
          </div>
        )}
      </div>
      </main>
      <Footer />
      <ViewsDialog job={viewsFor} onClose={() => setViewsFor(null)} />
    </div>
  );
}
