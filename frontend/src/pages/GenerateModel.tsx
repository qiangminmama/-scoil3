import { FormEvent, useEffect, useMemo, useRef, useState } from "react";
import { Link, useSearchParams } from "react-router-dom";
import {
  AlertTriangle,
  ArrowLeft,
  ArrowRight,
  Box,
  Check,
  CheckCircle2,
  Copy,
  Download,
  ExternalLink,
  Images,
  Info,
  Loader2,
  Maximize2,
  RefreshCw,
  Sparkles,
  Upload,
  Wallet,
  X,
} from "lucide-react";
import Nav from "../components/Nav";
import { PayModal } from "../components/PayModal";
import { Badge, Empty, Panel, PanelHead, Progress, Stat } from "../components/ui";
import { billingChanged, useBilling } from "../billing";
import {
  api,
  formatJobError,
  parseProgress,
  parseResult,
  type GeneratedViews,
  type Job,
  type JobLog,
} from "../api";

/* ---------- pipeline model ---------- */

const STAGES: [string, string][] = [
  ["seva", "SEVA 生成 24 个视角"],
  ["features", "提取图像特征"],
  ["matching", "匹配视角"],
  ["mapping", "相机校准"],
  ["undistort", "校正图像"],
  ["interface", "准备 OpenMVS"],
  ["densify", "稠密点云融合"],
  ["reconstruct", "生成网格"],
  ["refine", "精修网格"],
  ["texture", "烘焙贴图"],
  ["postprocess", "导出 GLB"],
];

const ANGLE_LABEL: Record<string, string> = {
  front: "正面",
  right: "右侧",
  back: "侧后方",
  left: "左侧",
  top: "俯视",
  bottom: "底面",
};

const FALLBACK_ANGLES = ["front", "right", "back", "left"];



function stageIndexOf(stage?: string | null): number {
  if (!stage) return -1;
  return STAGES.findIndex(([key]) => key === stage);
}

function angleLabel(angle: string): string {
  return ANGLE_LABEL[angle] ?? angle;
}

function fmtBytes(bytes?: number | null): string {
  if (!bytes || bytes <= 0) return "—";
  if (bytes < 1024 * 1024) return `${(bytes / 1024).toFixed(0)} KB`;
  return `${(bytes / 1024 / 1024).toFixed(1)} MB`;
}

function rememberBatch(batch: GeneratedViews) {
  try {
    localStorage.setItem(`sf.batch.${batch.id}`, JSON.stringify(batch.views));
  } catch {
    /* storage may be disabled; the fallback still renders four tiles */
  }
}

function restoreBatch(id: string): GeneratedViews {
  try {
    const raw = localStorage.getItem(`sf.batch.${id}`);
    if (raw) {
      const views = JSON.parse(raw) as { angle: string; url: string }[];
      if (Array.isArray(views) && views.length) return { id, views };
    }
  } catch {
    /* fall through to the four standard angles */
  }
  return {
    id,
    views: FALLBACK_ANGLES.map((angle) => ({
      angle,
      url: `/api/generated-views/${encodeURIComponent(id)}/${angle}.png`,
    })),
  };
}

export default function GenerateModel() {
  const [params, setParams] = useSearchParams();
  const jobId = params.get("job");
  const batchId = params.get("batch");
  const generationId = params.get("generation");
  const sevaId = params.get("seva");
  const [reference, setReference] = useState<File | null>(null);
  const [referenceUrl, setReferenceUrl] = useState("");
  const [generationStatus, setGenerationStatus] = useState("");
  const { me } = useBilling();

  const [batch, setBatch] = useState<GeneratedViews | null>(null);
  const [busy, setBusy] = useState<"images" | "mesh" | null>(null);
  const [error, setError] = useState("");
  const [payOpen, setPayOpen] = useState(false);
  const [job, setJob] = useState<Job | null>(null);
  const [jobMissing, setJobMissing] = useState(false);
  const [local, setLocal] = useState(false);
  const [workerOnline, setWorkerOnline] = useState<boolean | null>(null);
  const [imported, setImported] = useState(false);
  const [log, setLog] = useState<JobLog | null>(null);
  const [logOpen, setLogOpen] = useState(true);
  const [errorsOnly, setErrorsOnly] = useState(false);
  const [logStick, setLogStick] = useState(true);
  const [copied, setCopied] = useState(false);
  const [zoom, setZoom] = useState<{ url: string; label: string } | null>(null);
  const [tick, setTick] = useState(0);
  const logRef = useRef<HTMLPreElement | null>(null);
  const fileRef = useRef<HTMLInputElement | null>(null);

  const running =
    Boolean(jobId) && !jobMissing && (!job || job.status === "queued" || job.status === "running");
  const progress = parseProgress(job);
  const result = parseResult(job);
  const failed = job?.status === "failed" || job?.status === "canceled";
  const views = batch?.views ?? [];
  const noCredits = Boolean(me?.enforce) && (me?.credits ?? 0) <= 0;
  // A batch generated here was charged when the views were created; only an
  // imported sheet or a fresh photo set needs a new credit at reconstruct time.
  const reconstructNeedsCredit = !failed && (!batch || imported);
  const stageIndex = stageIndexOf(progress?.stage);
  const isSevaJob = job?.request_key.startsWith("seva-mvs-v1:") ?? false;
  const stages = isSevaJob ? STAGES : STAGES.slice(1);
  const displayStageIndex = isSevaJob ? stageIndex : stageIndex - 1;
  const percent =
    job?.status === "completed"
      ? 100
      : failed
        ? Math.max(6, (Math.max(0, displayStageIndex) / stages.length) * 100)
        : job
          ? ((Math.max(0, displayStageIndex) + (job.status === "running" ? 0.55 : 0)) / stages.length) * 100
          : 0;

  const elapsed = useMemo(() => {
    if (!job) return 0;
    void tick;
    if (job.status === "completed") return Math.round(job.updated - job.created);
    return Math.max(0, Math.round(Date.now() / 1000 - job.created));
  }, [job, tick]);

  const logText = log?.text ?? "";
  const shownLog = errorsOnly
    ? logText
        .split("\n")
        .filter((line) => /error|fail|fatal|segmentation|cannot|no good|exit code/i.test(line))
        .join("\n")
    : logText;

  /* ---------- data loading ---------- */

  useEffect(() => {
    void api
      .health()
      .then((health) => {
        setLocal(health.inference === "local-openmvs");
        setWorkerOnline(health.queue_worker?.online ?? null);
      })
      .catch(() => {});
  }, []);

  useEffect(() => {
    if (!reference) { setReferenceUrl(""); return; }
    const url = URL.createObjectURL(reference);
    setReferenceUrl(url);
    return () => URL.revokeObjectURL(url);
  }, [reference]);

  useEffect(() => {
    if (!generationId && !sevaId) return;
    let active = true;
    let timer: number | undefined;
    async function poll() {
      try {
        if (generationId) {
          setBusy("images");
          const task = await api.job(generationId);
          if (!active) return;
          if (task.status === "failed" || task.status === "canceled") {
            throw new Error(task.error || "A 服务器生成任务失败，请重新提交参考图。");
          }
          if (task.status !== "completed") {
            setGenerationStatus(task.status === "queued" ? "等待 A 服务器处理…" : "A 服务器正在生成 24 张多视图…");
            timer = window.setTimeout(() => void poll(), 3000);
            return;
          }
        }
        const run = await api.sevaRun((generationId || sevaId)!);
        if (!active) return;
        if (run.frames.length !== 24) throw new Error("A 服务器未返回完整的 24 张视图。");
        const next = { id: run.id, views: run.frames.map((frame, index) => ({
          angle: `视角 ${String(index + 1).padStart(2, "0")}`,
          url: frame.url,
        })) };
        setBatch(next);
        setImported(true);
        setBusy(null);
        setGenerationStatus("");
        if (generationId) setParams({ seva: run.id }, { replace: true });
      } catch (err) {
        if (!active) return;
        setError(err instanceof Error ? err.message : "读取 A 服务器结果失败。");
        setGenerationStatus("");
        setBusy(null);
      }
    }
    void poll();
    return () => { active = false; window.clearTimeout(timer); };
  }, [generationId, sevaId]);

  // Restore the generated views after a refresh. The URL only carries the
  // batch id, so the angle list is cached locally when the batch is created.
  useEffect(() => {
    if (!batchId) return;
    setBatch((current) => (current?.id === batchId ? current : restoreBatch(batchId)));
  }, [batchId]);

  useEffect(() => {
    if (!jobId) {
      setJob(null);
      setJobMissing(false);
      return;
    }
    let active = true;
    let timer: number | undefined;
    async function poll(id: string) {
      try {
        const current = await api.job(id);
        if (!active) return;
        setJob(current);
        setJobMissing(false);
        if (current.status === "queued" || current.status === "running") {
          timer = window.setTimeout(() => void poll(id), 2500);
        }
      } catch (err) {
        if (!active) return;
        const message = err instanceof Error ? err.message : "";
        if (message.startsWith("404:")) {
          setJobMissing(true);
          setJob(null);
          return;
        }
        timer = window.setTimeout(() => void poll(id), 4000);
      }
    }
    void poll(jobId);
    return () => {
      active = false;
      window.clearTimeout(timer);
    };
  }, [jobId]);

  useEffect(() => {
    if (!jobId) {
      setLog(null);
      return;
    }
    let active = true;
    let timer: number | undefined;
    async function pull() {
      try {
        const next = await api.jobLog(jobId!, 1600);
        if (!active) return;
        setLog(next);
        if (next.status === "queued" || next.status === "running") {
          timer = window.setTimeout(() => void pull(), 3000);
        }
      } catch {
        if (!active) return;
        timer = window.setTimeout(() => void pull(), 8000);
      }
    }
    void pull();
    return () => {
      active = false;
      window.clearTimeout(timer);
    };
  }, [jobId]);

  useEffect(() => {
    if (!running) return;
    const timer = window.setInterval(() => setTick((n) => n + 1), 1000);
    return () => window.clearInterval(timer);
  }, [running]);

  useEffect(() => {
    const el = logRef.current;
    if (el && logStick) el.scrollTop = el.scrollHeight;
  }, [logText, logStick, logOpen]);

  useEffect(() => {
    if (!zoom) return;
    const close = (event: KeyboardEvent) => event.key === "Escape" && setZoom(null);
    window.addEventListener("keydown", close);
    return () => window.removeEventListener("keydown", close);
  }, [zoom]);

  /* ---------- actions ---------- */

  async function generate(event?: FormEvent) {
    event?.preventDefault();
    if (!reference || busy || running) return;
    if (noCredits) {
      setError("");
      setPayOpen(true);
      return;
    }
    setBusy("images");
    setError("");
    try {
      const next = await api.generateReferenceViews(reference);
      setBatch(null);
      setJob(null);
      setJobMissing(false);
      setParams({ generation: next.id }, { replace: true });
      billingChanged();
    } catch (err) {
      const message = err instanceof Error ? err.message : "生成多视角图失败。";
      if (message.startsWith("402:")) {
        setPayOpen(true);
        setError("");
      } else {
        setError(message);
      }
    } finally {
      setBusy(null);
    }
  }

  async function importSheet(file: File) {
    setBusy("images");
    setError("");
    try {
      const next = await api.importViewSheet(file);
      rememberBatch(next);
      setBatch(next);
      setImported(true);
      setJob(null);
      setJobMissing(false);
      setParams({ batch: next.id }, { replace: true });
    } catch (err) {
      setError(err instanceof Error ? err.message : "导入图集失败。");
    } finally {
      setBusy(null);
    }
  }

  async function reconstruct() {
    if (busy || running) return;
    if (!batch && !failed) return;
    if (reconstructNeedsCredit && noCredits) {
      setError("");
      setPayOpen(true);
      return;
    }
    setBusy("mesh");
    setError("");
    try {
      const next =
        failed && job ? await api.rebuildJob(job.id)
        : sevaId ? await api.reconstructSevaViews(sevaId)
        : batch ? await api.reconstructGeneratedViews(batch.id)
        : null;
      if (!next) return;
      setJob(next);
      setJobMissing(false);
      setParams(sevaId ? { job: next.id, seva: sevaId } : batch ? { job: next.id, batch: batch.id } : { job: next.id }, { replace: true });
      billingChanged();
    } catch (err) {
      const message = err instanceof Error ? err.message : "提交 3D 重建失败。";
      if (message.startsWith("402:")) {
        setPayOpen(true);
        setError("");
      } else {
        setError(message);
      }
    } finally {
      setBusy(null);
    }
  }

  /* ---------- header state ---------- */

  const statusTone =
    job?.status === "completed" ? "emerald"
    : job?.status === "failed" ? "rose"
    : job?.status === "canceled" ? "amber"
    : job?.status === "running" ? "sky"
    : "slate";

  const statusText =
    job?.status === "completed" ? "重建完成"
    : job?.status === "failed" ? "重建失败"
    : job?.status === "canceled" ? "已取消"
    : job?.status === "queued" ? "已入队，等待 Worker"
    : job?.status === "running" ? (STAGES[stageIndex]?.[1] ?? "正在重建")
    : jobMissing ? "任务不存在或已被清理"
    : views.length ? "多视角已就绪，可以提交重建"
    : local ? "等待本地重建" : "等待 GPU 重建";

  return (
    <main className="min-h-screen bg-charcoal text-slate-100">
      <Nav />

      {/* ===== header ===== */}
      <header className="relative overflow-hidden border-b border-white/[.06]">
        <div className="pointer-events-none absolute inset-0 grid-bg" />
        <div
          className="pointer-events-none absolute inset-0"
          style={{
            background:
              "radial-gradient(50% 60% at 82% 0%, rgba(108,140,255,.14), transparent 65%), radial-gradient(40% 50% at 8% 10%, rgba(176,108,255,.10), transparent 65%)",
          }}
        />
        <div className="relative mx-auto max-w-6xl px-5 pb-9 pt-24 md:px-6">
          <Link
            to="/studio"
            className="inline-flex items-center gap-2 text-sm text-slate-400 transition-colors hover:text-white"
          >
            <ArrowLeft size={16} /> 返回 3D 工作台
          </Link>
          <div className="mt-6 flex flex-wrap items-end justify-between gap-6">
            <div>
              <p className="eyebrow mb-3">GENERATIVE 3D · MULTI-VIEW</p>
              <h1 className="text-3xl font-black tracking-tight md:text-5xl">
                参考图 <span className="text-slate-600">→</span> 多视角{" "}
                <span className="text-slate-600">→</span>{" "}
                <span className="hero-gradient-text">可漫游 3D</span>
              </h1>
              <p className="mt-3 max-w-2xl text-sm leading-relaxed text-slate-400 md:text-[15px]">
                先生成同一场景的多机位照片，再交给 COLMAP + OpenMVS 做真实三维重建。
                视角越多、覆盖越完整，稠密点云和网格越稳。
              </p>
            </div>
            <div className="flex flex-wrap items-center gap-3 text-[11px] text-slate-500">
              {me?.enforce && (
                <button
                  type="button"
                  onClick={() => setPayOpen(true)}
                  className={`inline-flex items-center gap-1.5 rounded-lg border px-2.5 py-1 transition-colors ${
                    noCredits
                      ? "border-amber-400/30 bg-amber-400/[.08] text-amber-200 hover:bg-amber-400/[.14]"
                      : "border-emerald-400/25 bg-emerald-400/[.08] text-emerald-200 hover:bg-emerald-400/[.14]"
                  }`}
                  title="购买建场额度"
                >
                  <Wallet size={12} /> 剩余 <span className="num">{me.credits}</span> 次
                  {noCredits && <span className="text-amber-200/80">· 去购买</span>}
                </button>
              )}
              <span className="inline-flex items-center gap-2">
                <span className={workerOnline === false ? "dot-live !bg-rose-400" : "dot-live"} />
                {workerOnline === false ? "队列 Worker 离线" : `GPU 目标 · ${local ? "本地" : "A 服务器"}`}
              </span>
            </div>
          </div>

          {/* step rail */}
          <ol className="mt-7 grid gap-2 sm:grid-cols-3">
            {[
              { n: "01", label: "上传参考图", done: Boolean(reference || sevaId), icon: Sparkles },
              { n: "02", label: `多视角图${views.length ? ` · ${views.length} 张` : ""}`, done: views.length > 0, icon: Images },
              { n: "03", label: "3D 重建", done: job?.status === "completed", icon: Box },
            ].map((step, i) => (
              <li
                key={step.n}
                className={`flex items-center gap-3 rounded-xl border px-4 py-3 transition ${
                  step.done
                    ? "border-accent/30 bg-accent/[.07]"
                    : "border-white/[.06] bg-white/[.02]"
                }`}
              >
                <span
                  className={`grid h-7 w-7 shrink-0 place-items-center rounded-lg text-[11px] font-mono font-bold ${
                    step.done ? "accent-gradient text-white" : "bg-white/[.06] text-slate-400"
                  }`}
                >
                  {step.done ? <Check size={14} /> : step.n}
                </span>
                <span className="flex items-center gap-2 text-sm">
                  <step.icon size={15} className={step.done ? "text-accent" : "text-slate-600"} />
                  <span className={step.done ? "text-slate-100" : "text-slate-400"}>{step.label}</span>
                </span>
                {i < 2 && <ArrowRight size={14} className="ml-auto hidden text-slate-700 sm:block" />}
              </li>
            ))}
          </ol>
        </div>
      </header>

      {/* ===== body ===== */}
      <div className="mx-auto grid max-w-6xl gap-5 px-5 py-8 md:px-6 lg:grid-cols-[minmax(0,1fr)_336px]">
        <div className="space-y-5">
          {/* prompt */}
          <Panel>
            <form onSubmit={generate}>
              <div className="p-5">
                <label htmlFor="reference-image" className="text-sm font-medium text-slate-200">参考图</label>
                <p className="mt-2 text-xs text-slate-400">上传主体完整、清晰的单物体图片。透明 PNG 会保留主体并自动加白色留边；普通照片建议使用简单背景。</p>
                <p className="mt-2 text-xs text-amber-200/80">当前生成 24 张约 40° 范围的连续视图（含参考机位），用于局部重建；尚不能保证完整背面。</p>
                <input id="reference-image" type="file" accept="image/png,image/jpeg,image/webp"
                  disabled={Boolean(busy) || running} className="field mt-3"
                  onChange={(event) => {
                    const file = event.currentTarget.files?.[0];
                    if (!file) return;
                    if (file.size > 25 * 1024 * 1024) { setError("参考图不能超过 25 MiB。"); return; }
                    setReference(file); setError("");
                  }} />
                {referenceUrl && <img src={referenceUrl} alt="参考图预览" className="mt-3 max-h-64 rounded-xl object-contain" />}
                {generationStatus && <p role="status" className="mt-3 text-sm text-accent">{generationStatus}</p>}

              </div>
              <div className="flex flex-wrap items-center gap-3 border-t border-white/[.06] px-5 py-4">
                <button
                  type="submit"
                  disabled={!reference || Boolean(busy) || running}
                  className="btn-primary"
                >
                  {busy === "images" ? <Loader2 size={16} className="animate-spin" /> : <Sparkles size={16} />}
                  {busy === "images"
                    ? "正在生成多视角…"
                    : noCredits
                      ? "额度不足 · 购买后生成"
                      : "生成 24 张多视图"}
                </button>
                <button
                  type="button"
                  disabled={Boolean(busy) || running}
                  onClick={() => fileRef.current?.click()}
                  className="btn-ghost"
                >
                  <Upload size={15} /> 导入已有图集
                </button>
                <input
                  ref={fileRef}
                  type="file"
                  accept="image/*"
                  className="sr-only"
                  onChange={(event) => {
                    const file = event.currentTarget.files?.[0];
                    event.currentTarget.value = "";
                    if (file) void importSheet(file);
                  }}
                />
                <span className="ml-auto hidden items-center gap-1 text-[11px] text-slate-600 sm:inline-flex">
                  <kbd className="rounded border border-white/10 bg-white/[.04] px-1.5 py-0.5 font-mono">
                    ⌘/Ctrl
                  </kbd>
                  +
                  <kbd className="rounded border border-white/10 bg-white/[.04] px-1.5 py-0.5 font-mono">
                    Enter
                  </kbd>
                </span>
              </div>
            </form>
          </Panel>

          {/* views */}
          <Panel>
            <PanelHead
              title="多视角预览"
              icon={<Images size={15} />}
              aside={
                <>
                  <span className="num">
                    {views.length ? `${views.length} 张` : "尚未生成"}
                    {imported && views.length ? " · 导入" : ""}
                  </span>
                  {views.length > 0 && views.length < 8 && (
                    <span className="inline-flex items-center gap-1 text-amber-300/90">
                      <AlertTriangle size={12} /> 覆盖偏少
                    </span>
                  )}
                </>
              }
            />
            <div className="p-4">
              {views.length === 0 ? (
                <Empty>
                  <div className="flex flex-col items-center gap-2">
                    <Images size={26} className="text-slate-600" />
                    <p>生成后这里会按视角排列，逐张确认内容是否一致。</p>
                  </div>
                </Empty>
              ) : (
                <div
                  className={`grid gap-2.5 ${
                    views.length <= 4
                      ? "grid-cols-2 md:grid-cols-4"
                      : views.length <= 8
                        ? "grid-cols-2 sm:grid-cols-4"
                        : "grid-cols-3 sm:grid-cols-4 xl:grid-cols-6"
                  }`}
                >
                  {views.map((view, index) => (
                    <figure
                      key={view.angle}
                      className="tile group relative overflow-hidden rounded-xl border border-white/10 bg-black/30"
                    >
                      <button
                        type="button"
                        onClick={() => setZoom({ url: view.url, label: angleLabel(view.angle) })}
                        className="relative block aspect-[3/2] w-full"
                        title="查看大图"
                      >
                        <img
                          src={view.url}
                          alt={angleLabel(view.angle)}
                          loading="lazy"
                          className="tile-img"
                        />
                        <span className="absolute right-1.5 top-1.5 rounded-md bg-black/60 px-1.5 py-0.5 font-mono text-[10px] text-slate-300 opacity-0 backdrop-blur transition group-hover:opacity-100">
                          <Maximize2 size={11} />
                        </span>
                      </button>
                      <figcaption className="flex items-center justify-between border-t border-white/[.06] px-2.5 py-1.5 text-[11px] text-slate-400">
                        <span className="truncate">{angleLabel(view.angle)}</span>
                        <span className="num text-slate-600">
                          {String(index + 1).padStart(2, "0")}
                        </span>
                      </figcaption>
                    </figure>
                  ))}
                </div>
              )}

              {views.length > 0 && views.length < 8 && (
                <p className="mt-3 flex items-start gap-2 rounded-lg border border-amber-400/20 bg-amber-400/[.06] px-3 py-2 text-[11px] leading-relaxed text-amber-100/80">
                  <Info size={13} className="mt-0.5 shrink-0" />
                  当前只有 {views.length} 个正面附近视角。实测 4 视角在稠密融合阶段会得到 0 个点；
                  需要背面、左右两侧和高处俯视，8–24 张才能稳定出网格。
                </p>
              )}
            </div>
          </Panel>

          {/* submit */}
          <div className="flex flex-wrap items-center gap-3">
            <button
              type="button"
              onClick={() => void reconstruct()}
              disabled={(!batch && !failed) || Boolean(busy) || running || job?.status === "completed"}
              className="btn-primary"
            >
              {busy === "mesh" ? <Loader2 size={16} className="animate-spin" /> : <Box size={16} />}
              {busy === "mesh"
                ? "正在提交…"
                : failed
                  ? "重试 3D 重建"
                  : `用这 ${views.length || 0} 张图生成 3D`}
            </button>
            {views.length > 0 && (
              <button
                type="button"
                onClick={() => {
                  setBatch(null);
                  setJob(null);
                  setJobMissing(false);
                  setLog(null);
                  setParams({}, { replace: true });
                }}
                disabled={Boolean(busy) || running}
                className="btn-ghost"
              >
                <RefreshCw size={15} /> 重新生成
              </button>
            )}
            <span className="text-[11px] text-slate-500">
              {failed
                ? "失败重试不扣额度。"
                : reconstructNeedsCredit && me?.enforce
                  ? noCredits
                    ? "提交需要 1 次建场额度，当前不足。"
                    : "提交时扣 1 次建场额度；同一批图重试不再扣费。"
                  : "这组视角图已付过额度，重建不再扣费。"}
              提交后由 A 机 GPU 执行 10 个阶段，日志实时回传。
            </span>
          </div>

          {workerOnline === false && (
            <div
              role="alert"
              className="flex items-start gap-2.5 rounded-xl border border-amber-400/25 bg-amber-400/[.08] px-4 py-3 text-sm text-amber-100"
            >
              <AlertTriangle size={16} className="mt-0.5 shrink-0" />
              <div>
                队列 Worker 当前离线。可以生成和查看多视角图，但提交重建会返回明确错误，不会静默排队。
              </div>
            </div>
          )}

          {jobMissing && (
            <div
              role="alert"
              className="flex items-start justify-between gap-3 rounded-xl border border-white/10 bg-white/[.03] px-4 py-3 text-sm text-slate-300"
            >
              <span className="flex items-start gap-2.5">
                <Info size={16} className="mt-0.5 shrink-0 text-amber-300" />
                任务 {jobId} 不存在或已被清理，页面不会继续等待。
              </span>
              <button
                type="button"
                className="btn-quiet"
                onClick={() => setParams(batch ? { batch: batch.id } : {}, { replace: true })}
              >
                <X size={13} /> 关闭
              </button>
            </div>
          )}

          {error && (
            <div
              role="alert"
              className="flex items-start gap-2.5 rounded-xl border border-rose-400/25 bg-rose-400/[.08] px-4 py-3 text-sm text-rose-200"
            >
              <AlertTriangle size={16} className="mt-0.5 shrink-0" />
              <span className="break-words">{error}</span>
            </div>
          )}

          {job?.status === "failed" && job.error && (
            <div
              role="alert"
              className="rounded-xl border border-rose-400/25 bg-rose-400/[.08] px-4 py-3 text-sm text-rose-200"
            >
              <div className="mb-1 font-medium">失败原因</div>
              <p className="leading-relaxed text-rose-200/90">{formatJobError(job.error)}</p>
            </div>
          )}

          {/* result */}
          {job?.status === "completed" && (
            <Panel>
              <PanelHead
                title="交付结果"
                icon={<CheckCircle2 size={15} className="text-emerald-400" />}
                aside={
                  <Badge tone={result?.qualityStatus === "needs_review" ? "amber" : "emerald"}>
                    {result?.qualityStatus ?? "completed"}
                  </Badge>
                }
              />
              {result?.warnings?.length ? (
                <div className="mx-4 mt-4 rounded-lg border border-amber-400/20 bg-amber-400/[.06] p-3 text-xs text-amber-100/90">
                  <p className="font-medium">模型已生成，质量仍需检查</p>
                  <ul className="mt-2 list-disc space-y-1 pl-4">
                    {result.warnings.map((warning, index) => <li key={index}>{warning}</li>)}
                  </ul>
                </div>
              ) : null}
              <div className="grid gap-2.5 p-4 sm:grid-cols-3 lg:grid-cols-3">
                <Stat
                  label="三角面"
                  value={result?.geometryReport?.triangles?.toLocaleString() ?? "—"}
                  hint={result?.faces ? `${(result.faces / 1e6).toFixed(2)}M faces` : undefined}
                />
                <Stat label="顶点" value={result?.geometryReport?.vertices?.toLocaleString() ?? "—"} />
                <Stat
                  label="UV 覆盖"
                  value={
                    result?.geometryReport?.triangles && result.geometryReport.uvTriangles
                      ? `${Math.round((result.geometryReport.uvTriangles / result.geometryReport.triangles) * 100)}%`
                      : "—"
                  }
                />
                <Stat label="GLB 体积" value={fmtBytes(result?.geometryReport?.fileBytes)} />
                <Stat
                  label="输入视图"
                  value={
                    result?.registered_views && result?.input_views
                      ? `${result.registered_views}/${result.input_views}`
                      : (result?.config?.inputImages ?? result?.inputImages ?? "—")
                  }
                  hint={result?.registered_views ? "注册 / 输入" : undefined}
                />
                <Stat label="耗时" value={result?.elapsedSeconds ? `${result.elapsedSeconds}s` : "—"} />
              </div>
              {result?.warnings?.length ? (
                <ul className="space-y-1.5 border-t border-white/[.06] px-4 py-3 text-[11px] leading-relaxed text-amber-200/80">
                  {result.warnings.map((warning) => (
                    <li key={warning} className="flex gap-2">
                      <AlertTriangle size={12} className="mt-0.5 shrink-0" />
                      <span>{warning}</span>
                    </li>
                  ))}
                </ul>
              ) : null}
              <div className="flex flex-wrap items-center gap-3 border-t border-white/[.06] px-4 py-3.5">
                <Link to={`/embed/${job.id}`} className="btn-primary">
                  <ExternalLink size={15} /> 打开 3D 预览
                </Link>
                <a href={`/api/jobs/${job.id}/export`} download className="btn-ghost">
                  <Download size={15} /> 下载 GLB
                </a>
                <Link to="/jobs" className="ml-auto btn-quiet">
                  在任务列表中查看 <ArrowRight size={13} />
                </Link>
              </div>
            </Panel>
          )}

          {/* remote log */}
          {jobId && (
            <Panel>
              <PanelHead
                title={
                  <span className="inline-flex items-center gap-2">
                    远程执行日志
                    <span
                      className={`h-1.5 w-1.5 rounded-full ${
                        log?.status === "running" ? "bg-sky-400" : log?.status === "failed" ? "bg-rose-400" : "bg-slate-600"
                      }`}
                    />
                  </span>
                }
                aside={
                  <>
                    <span className="num">{log?.lines ?? 0} 行</span>
                    <span className="num">{fmtBytes(log?.bytes)}</span>
                    <button type="button" className="btn-quiet" onClick={() => setErrorsOnly((v) => !v)}>
                      {errorsOnly ? "显示全部" : "只看错误"}
                    </button>
                    <button
                      type="button"
                      className="btn-quiet"
                      onClick={() =>
                        void api
                          .jobLog(jobId, 1600)
                          .then(setLog)
                          .catch(() => {})
                      }
                    >
                      <RefreshCw size={12} /> 刷新
                    </button>
                    <button
                      type="button"
                      className="btn-quiet"
                      onClick={() => {
                        void navigator.clipboard?.writeText(shownLog).then(() => {
                          setCopied(true);
                          window.setTimeout(() => setCopied(false), 1500);
                        });
                      }}
                    >
                      <Copy size={12} /> {copied ? "已复制" : "复制"}
                    </button>
                    <a href={api.jobLogUrl(jobId)} className="btn-quiet text-sky-300 hover:text-sky-200">
                      <Download size={12} /> 下载
                    </a>
                    <button type="button" className="btn-quiet" onClick={() => setLogOpen((v) => !v)}>
                      {logOpen ? "收起" : "展开"}
                    </button>
                  </>
                }
              />
              {logOpen &&
                (shownLog.trim() ? (
                  <pre
                    ref={logRef}
                    onScroll={(event) => {
                      const el = event.currentTarget;
                      setLogStick(el.scrollHeight - el.scrollTop - el.clientHeight < 40);
                    }}
                    className="max-h-80 overflow-auto whitespace-pre-wrap break-words px-4 py-3 font-mono text-[11px] leading-relaxed text-emerald-200/85"
                  >
                    {shownLog}
                  </pre>
                ) : (
                  <p className="px-4 py-6 text-sm text-slate-500">
                    {errorsOnly
                      ? "没有匹配的错误行。"
                      : "尚无远端日志。Worker 领取任务后，pipeline 输出会同步到这里。"}
                  </p>
                ))}
            </Panel>
          )}
        </div>

        {/* ===== side rail ===== */}
        <aside className="space-y-4 self-start lg:sticky lg:top-20">
          <Panel className="overflow-hidden">
            <PanelHead
              title="运行状态"
              aside={<Badge tone={statusTone}>{job?.status ?? (views.length ? "ready" : "idle")}</Badge>}
            />
            <div className="space-y-4 p-4">
              <div>
                <div className="flex items-baseline justify-between gap-2">
                  <span className="text-sm text-slate-200">{statusText}</span>
                  <span className="num text-xs text-slate-500">{Math.round(percent)}%</span>
                </div>
                <div className="mt-2">
                  <Progress
                    value={percent}
                    tone={job?.status === "completed" ? "emerald" : failed ? "rose" : "accent"}
                    animated={job?.status === "running" || job?.status === "queued"}
                  />
                </div>
                <div className="mt-2 flex items-center justify-between text-[11px] text-slate-500">
                  <span className="num">{job ? `已用 ${elapsed}s` : "尚未提交"}</span>
                  {jobId && <span className="num truncate">{jobId.slice(0, 10)}</span>}
                </div>
              </div>

              <div className="hairline" />

              <ol className="space-y-1.5">
                {stages.map(([key, label], index) => {
                  const active = job?.status === "running" && index === displayStageIndex;
                  const done = job?.status === "completed" || index < displayStageIndex;
                  const broke = failed && index === displayStageIndex;
                  return (
                    <li
                      key={key}
                      className={`flex items-center gap-2.5 rounded-lg px-2 py-1 text-[12px] ${
                        active ? "bg-accent/10 text-slate-100" : done ? "text-slate-400" : "text-slate-600"
                      }`}
                    >
                      <span
                        className={`grid h-4 w-4 shrink-0 place-items-center rounded-full border text-[9px] ${
                          broke
                            ? "border-rose-400/60 bg-rose-400/15 text-rose-300"
                            : done
                              ? "border-emerald-400/50 bg-emerald-400/15 text-emerald-300"
                              : active
                                ? "border-accent/60 bg-accent/15 text-accent"
                                : "border-white/10 text-transparent"
                        }`}
                      >
                        {broke ? <X size={10} /> : done ? <Check size={10} /> : active ? <Loader2 size={10} className="animate-spin" /> : "·"}
                      </span>
                      <span className={active ? "font-medium" : ""}>{label}</span>
                      {active && <span className="ml-auto num text-[10px] text-accent">RUN</span>}
                    </li>
                  );
                })}
              </ol>
            </div>
          </Panel>

          <Panel>
            <PanelHead title="质量判据" icon={<Info size={14} />} />
            <div className="space-y-2.5 p-4 text-[12px] leading-relaxed text-slate-400">
              <p>
                <span className="text-slate-200">视角覆盖</span>：正面 4 张在稠密融合阶段实测为 0 点；
                加入背面、左右和高处俯视后，24 张可稳定出网格。
              </p>
              <p>
                <span className="text-slate-200">看数字，不看效果图</span>：注册率、重投影误差、稠密点数、
                网格面数与 UV 覆盖率，全部来自远端管线日志。
              </p>
              <p>
                <span className="text-slate-200">执行完成 ≠ 质量通过</span>：自动检查不通过时仍标记{" "}
                <code className="rounded bg-white/[.06] px-1 font-mono text-[11px]">needs_review</code>。
              </p>
            </div>
          </Panel>
        </aside>
      </div>

      {zoom && (
        <div
          role="dialog"
          aria-modal="true"
          aria-label={zoom.label}
          onClick={() => setZoom(null)}
          className="fixed inset-0 z-50 grid place-items-center bg-black/80 p-6 backdrop-blur-sm"
        >
          <div className="relative max-h-full w-full max-w-5xl" onClick={(e) => e.stopPropagation()}>
            <img src={zoom.url} alt={zoom.label} className="max-h-[85vh] w-full rounded-2xl object-contain" />
            <div className="mt-3 flex items-center justify-between text-sm text-slate-300">
              <span>{zoom.label}</span>
              <div className="flex items-center gap-3">
                <a href={zoom.url} target="_blank" rel="noreferrer" className="btn-quiet text-sky-300">
                  <ExternalLink size={13} /> 原图
                </a>
                <button type="button" className="btn-quiet" onClick={() => setZoom(null)}>
                  <X size={14} /> 关闭
                </button>
              </div>
            </div>
          </div>
        </div>
      )}
      <PayModal
        open={payOpen}
        onClose={() => setPayOpen(false)}
        onPaid={() => billingChanged()}
      />
    </main>
  );
}
