import { Suspense, useEffect, useMemo, useRef, useState } from "react";
import { Link, useNavigate, useSearchParams } from "react-router-dom";
import { Canvas, useThree } from "@react-three/fiber";
import { OrbitControls, useGLTF, useProgress } from "@react-three/drei";
import * as THREE from "three";
import { RoomEnvironment } from "three/examples/jsm/environments/RoomEnvironment.js";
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
  Info,
  Loader2,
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
import { useAuth } from "../auth";
import {
  api,
  formatJobError,
  parseProgress,
  parseResult,
  type Job,
  type JobLog,
} from "../api";

/* ---------- pipeline model ---------- */

const STAGES: [string, string][] = [
  ["preparing", "准备任务"],
  ["generating", "GPU 生成"],
  ["postprocess", "构建预览"],
];

// Auto mode starts with a SEVA pass that builds the turnaround sheet.
const AUTO_STAGES: [string, string][] = [["seva", "生成转面图"], ...STAGES];

// UniRig auto-binding pipeline stages.
const RIG_STAGES: [string, string][] = [
  ["skeleton", "预测骨架"],
  ["skinning", "计算蒙皮权重"],
  ["merging", "合并骨骼与模型"],
  ["animating", "生成预设动画"],
  ["completed", "完成"],
];

const ANIM_LABELS: Record<string, string> = {
  idle: "待机",
  sway: "摇摆",
  bounce: "弹跳",
  turn: "转圈",
  wave: "摆动",
};

const QUALITIES: {
  id: "fast" | "standard" | "high";
  label: string;
  hint: string;
  note: string;
}[] = [
  { id: "fast", label: "快速", hint: "约 1–2 分钟 · 25 万面 · 2048 贴图", note: "适合先看形态" },
  { id: "standard", label: "标准", hint: "约 7–9 分钟 · 150 万面 · 8192 贴图 · 4096 法线", note: "推荐" },
  { id: "high", label: "高清", hint: "约 18–22 分钟 · 200 万面 · 8192 贴图 · 4096 法线 · 2048 体素", note: "细节最多" },
];

function stageIndexOf(stage?: string | null, stages: [string, string][] = STAGES): number {
  if (!stage) return -1;
  return stages.findIndex(([key]) => key === stage);
}

function fmtBytes(bytes?: number | null): string {
  if (!bytes || bytes <= 0) return "—";
  if (bytes < 1024 * 1024) return `${(bytes / 1024).toFixed(0)} KB`;
  return `${(bytes / 1024 / 1024).toFixed(1)} MB`;
}

/** Frames the model in view regardless of its reconstruction scale. */
function Mesh({
  url,
  clip,
  playing,
  onClips,
}: {
  url: string;
  clip?: string;
  playing?: boolean;
  onClips?: (names: string[]) => void;
}) {
  const gltf = useGLTF(url);
  const { gl } = useThree();
  const ref = useRef<THREE.Group>(null);
  const mixerRef = useRef<THREE.AnimationMixer | null>(null);
  useEffect(() => {
    onClips?.((gltf.animations ?? []).map((c) => c.name));
  }, [gltf, onClips]);
  useEffect(() => {
    const clips = gltf.animations ?? [];
    if (!clips.length) return;
    const mixer = new THREE.AnimationMixer(gltf.scene);
    const target = clips.find((c) => c.name === clip) ?? clips[0];
    const action = mixer.clipAction(target);
    action.reset();
    action.play();
    mixerRef.current = mixer;
    let frame = 0;
    let last = performance.now();
    const tick = (now: number) => {
      const dt = Math.min(0.1, (now - last) / 1000);
      last = now;
      if (playing !== false) mixer.update(dt);
      frame = requestAnimationFrame(tick);
    };
    frame = requestAnimationFrame(tick);
    return () => {
      cancelAnimationFrame(frame);
      mixer.stopAllAction();
      mixerRef.current = null;
    };
  }, [gltf, clip, playing]);
  useEffect(() => {
    // Max anisotropy keeps the 4K/8K atlas crisp at grazing angles.
    const max = gl.capabilities.getMaxAnisotropy();
    gltf.scene.traverse((node) => {
      const mesh = node as THREE.Mesh;
      const materials = Array.isArray(mesh.material)
        ? mesh.material
        : mesh.material
          ? [mesh.material]
          : [];
      for (const material of materials) {
        const record = material as unknown as Record<string, unknown>;
        for (const key of ["map", "normalMap", "roughnessMap", "metalnessMap", "aoMap"]) {
          const texture = record[key] as THREE.Texture | null | undefined;
          if (texture) {
            texture.anisotropy = max;
            texture.needsUpdate = true;
          }
        }
        material.needsUpdate = true;
      }
    });
  }, [gltf, gl]);
  useEffect(() => {
    const group = ref.current;
    if (!group) return;
    const box = new THREE.Box3().setFromObject(group);
    const center = box.getCenter(new THREE.Vector3());
    const size = box.getSize(new THREE.Vector3()).length() || 1;
    const scale = 4 / size;
    group.scale.setScalar(scale);
    group.position.copy(center).multiplyScalar(-scale);
  }, [gltf]);
  return (
    <group ref={ref}>
      <primitive object={gltf.scene} />
    </group>
  );
}

/** drei's loading manager, rendered as an HTML overlay over the canvas. */
function ViewerLoading() {
  const { active, progress } = useProgress();
  if (!active) return null;
  return (
    <div className="pointer-events-none absolute inset-0 grid place-items-center bg-black/25 text-sm text-slate-300">
      <span className="rounded-lg bg-black/50 px-3 py-1.5">模型加载中… {Math.round(progress)}%</span>
    </div>
  );
}

export default function GenerateModel() {
  const [params, setParams] = useSearchParams();
  const jobId = params.get("job");
  const [reference, setReference] = useState<File | null>(null);
  const [referenceUrl, setReferenceUrl] = useState("");
  const [quality, setQuality] = useState<"fast" | "standard" | "high">("standard");
  const [qualityText, setQualityText] = useState<
    Record<string, { label?: string; hint?: string; note?: string }>
  >({});
  useEffect(() => {
    let alive = true;
    fetch("/api/quality")
      .then((r) => (r.ok ? r.json() : null))
      .then((data) => {
        if (alive && data?.tiers) setQualityText(data.tiers);
      })
      .catch(() => {});
    return () => {
      alive = false;
    };
  }, []);
  const { me } = useBilling();
  const [busy, setBusy] = useState(false);
  const [error, setError] = useState("");
  const [notice, setNotice] = useState("");
  const [payOpen, setPayOpen] = useState(false);
  const [job, setJob] = useState<Job | null>(null);
  const [jobMissing, setJobMissing] = useState(false);
  const [workerOnline, setWorkerOnline] = useState<boolean | null>(null);
  const [log, setLog] = useState<JobLog | null>(null);
  const [logOpen, setLogOpen] = useState(true);
  const [errorsOnly, setErrorsOnly] = useState(false);
  const [copied, setCopied] = useState(false);
  const navigate = useNavigate();
  const { user, requireEmailVerify } = useAuth();
  const [resendNote, setResendNote] = useState("");
  const [earlyMesh, setEarlyMesh] = useState(false);
  const [clips, setClips] = useState<string[]>([]);
  const [clipName, setClipName] = useState("");
  const [animPlaying, setAnimPlaying] = useState(true);
  const [rigBusy, setRigBusy] = useState(false);
  const [lightViewer, setLightViewer] = useState(false);
  const [showProjected, setShowProjected] = useState(true);
  const [projectedAvailable, setProjectedAvailable] = useState(false);
  const [mode, setMode] = useState<"single" | "multiview" | "auto">("single");
  const [tick, setTick] = useState(0);
  const logRef = useRef<HTMLPreElement | null>(null);
  const fileRef = useRef<HTMLInputElement | null>(null);

  const running =
    Boolean(jobId) && !jobMissing && (!job || job.status === "queued" || job.status === "running");
  const progress = parseProgress(job);
  const result = parseResult(job);
  const failed = job?.status === "failed" || job?.status === "canceled";
  const noCredits = Boolean(me?.enforce) && (me?.credits ?? 0) <= 0;
  const isRig = Boolean(job?.request_key.startsWith("rig-v1:"));
  const stages = job?.request_key.startsWith("pixal-auto-v1:")
    ? AUTO_STAGES
    : isRig
      ? RIG_STAGES
      : STAGES;
  const stageIndex = stageIndexOf(progress?.stage, stages);
  const queued = job?.status === "queued" || (progress?.queuePosition ?? 0) > 0;

  /* Real progress: ComfyUI reports the executing node and sampler step over
     /ws; the worker converts that into nodeIndex/nodeCount/fraction. */
  const fraction = typeof progress?.fraction === "number" ? progress.fraction : null;
  const percent =
    job?.status === "completed"
      ? 100
      : failed
        ? 34 + Math.round(26 * (fraction ?? 0))
        : !job
          ? 0
          : progress?.stage === "seva"
            ? 5
            : progress?.stage === "projecting"
              ? 95
            : !progress || progress.stage === "preparing"
              ? 8
              : progress.stage === "generating"
                ? queued
                  ? 12
                  : fraction != null
                    ? 16 + Math.round(70 * fraction)
                    : 20
                : progress.stage === "postprocess"
                  ? 92
                  : 6;

  const elapsed = useMemo(() => {
    if (!job) return 0;
    void tick;
    if (job.status === "completed" || job.status === "failed") return Math.round(job.updated - job.created);
    return Math.max(0, Math.round(Date.now() / 1000 - job.created));
  }, [job, tick]);

  const statusText =
    job?.status === "completed" ? "生成完成"
    : job?.status === "failed" ? "生成失败"
    : job?.status === "canceled" ? "已取消"
    : job?.status === "queued" ? "已入队，等待 GPU"
    : job?.status === "running"
      ? progress?.stage === "seva"
        ? "正在生成四视图转面图（SEVA，约 2–3 分钟）"
        : progress?.stage === "projecting"
          ? "生成完成，正在把原图重投影到模型贴图"
          : progress?.stage === "preparing"
          ? "准备任务：上传图片、载入工作流"
          : progress?.stage === "generating"
            ? queued
              ? `排队第 ${progress?.queuePosition} 位`
              : progress?.nodeLabel
                ? `GPU 生成中 · ${progress.nodeLabel}${progress.step ? ` ${progress.step}/${progress.steps ?? "?"} 步` : ""}`
                : "GPU 生成中"
            : progress?.stage === "postprocess"
              ? "生成完成，正在构建预览与 LOD"
              : "正在生成"
      : (progress?.stage ?? "等待 GPU（排队中）");

  const logText = log?.text ?? "";
  const shownLog = errorsOnly
    ? logText
        .split("\n")
        .filter((line) => /error|fail|fatal|segmentation|cannot|no good|exit code|traceback/i.test(line))
        .join("\n")
    : logText;

  /* ---------- data loading ---------- */

  useEffect(() => {
    void api
      .health()
      .then((health) => setWorkerOnline(health.queue_worker?.online ?? null))
      .catch(() => {});
  }, []);

  useEffect(() => {
    if (!reference) { setReferenceUrl(""); return; }
    const url = URL.createObjectURL(reference);
    setReferenceUrl(url);
    return () => URL.revokeObjectURL(url);
  }, [reference]);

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
          timer = window.setTimeout(() => void poll(id), 2000);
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
        const next = await api.jobLog(jobId!, 400);
        if (!active) return;
        setLog(next);
        if (next.status === "queued" || next.status === "running") {
          timer = window.setTimeout(() => void pull(), 3000);
        }
      } catch {
        if (!active) return;
        timer = window.setTimeout(() => void pull(), 6000);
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
    if (el) el.scrollTop = el.scrollHeight;
  }, [logText, logOpen]);

  /* ---------- actions ---------- */

  async function rigIt() {
    if (!job || rigBusy) return;
    if (me?.enforce && !user) {
      navigate("/signup?next=/generate");
      return;
    }
    setRigBusy(true);
    setError("");
    setNotice("");
    try {
      const next = await api.rigJob(job.id);
      setJob(next);
      setClips([]);
      setClipName("");
      setParams({ job: next.id }, { replace: true });
      billingChanged();
      if ((next as unknown as { reused?: boolean }).reused) {
        setNotice("这个模型已经绑定过骨骼，已直接复用结果。");
      }
    } catch (err) {
      const raw = err instanceof Error ? err.message : "";
      if (raw.startsWith("401:")) {
        navigate("/signup?next=/generate");
      } else if (raw.startsWith("402:")) {
        setPayOpen(true);
      } else {
        setError(raw.replace(/^\d{3}:\s*/, "") || "自动绑定失败。");
      }
    } finally {
      setRigBusy(false);
    }
  }

  async function generate() {
    if (!reference || busy || running) return;
    if (me?.enforce && !user) {
      navigate("/signup?next=/generate");
      return;
    }
    if (noCredits) {
      setError("");
      setPayOpen(true);
      return;
    }
    setBusy(true);
    setError("");
    setNotice("");
    setJob(null);
    setJobMissing(false);
    setLog(null);
    try {
      const next =
        mode === "auto"
          ? await api.submitPixalAutoJob(reference, quality)
          : mode === "multiview"
            ? await api.submitPixalMvJob(reference, quality)
            : await api.submitPixalJob(reference, quality);
      setJob(next);
      if ((next as unknown as { reused?: boolean }).reused) {
        setNotice("相同照片与档位已经生成过，已直接复用结果；要重新计算请点「用同一张图重新生成」。");
      }
      setParams({ job: next.id }, { replace: true });
      billingChanged();
    } catch (err) {
      const raw = err instanceof Error ? err.message : "";
      if (raw.startsWith("401:")) {
        navigate("/signup?next=/generate");
      } else if (raw.startsWith("402:")) {
        setPayOpen(true);
      } else {
        setError(raw.replace(/^\d{3}:\s*/, "") || "提交生成失败。");
      }
    } finally {
      setBusy(false);
    }
  }

  async function retry() {
    if (!job || busy) return;
    setBusy(true);
    setError("");
    try {
      const next = await api.rebuildJob(job.id);
      setJob(next);
      setParams({ job: next.id }, { replace: true });
    } catch (err) {
      setError(err instanceof Error ? err.message : "重新提交失败。");
    } finally {
      setBusy(false);
    }
  }

  function reset() {
    setNotice("");
    setJob(null);
    setJobMissing(false);
    setLog(null);
    setReference(null);
    setError("");
    setParams({}, { replace: true });
  }

  const statusTone =
    job?.status === "completed" ? "emerald"
    : job?.status === "failed" ? "rose"
    : job?.status === "canceled" ? "amber"
    : job?.status === "running" ? "sky"
    : "slate";

  // Full-resolution GLB by default: what the pipeline actually produced. The
  // light preview (preview.glb, 8万面) is one click away for slow links. The
  // version query busts any cached copy of a previous file.
  const baseMesh = job ? `/api/jobs/${job.id}/mesh?v=${Math.round(job.updated)}` : "";
  const projectedMesh = job
    ? `/api/jobs/${job.id}/mesh-projected?v=${Math.round(job.updated)}`
    : "";
  const projectedProbe = job ? `${projectedMesh}&lod=1` : "";
  const viewerUrl = job
    ? job.status !== "completed"
      ? baseMesh
      : showProjected && projectedAvailable
        ? lightViewer
          ? `${projectedMesh}&lod=1`
          : projectedMesh
        : lightViewer
          ? `/api/jobs/${job.id}/mesh?lod=1&v=${Math.round(job.updated)}`
          : baseMesh
    : "";
  const viewerReady = job?.status === "completed" || earlyMesh;

  // ComfyUI exports mesh.glb before LODs/projection finish. Probe for it while
  // post-processing runs, then show the model without waiting for that phase.
  useEffect(() => {
    if (!job || job.status !== "running") {
      setEarlyMesh(false);
      return;
    }
    if (progress?.stage !== "postprocess" && progress?.stage !== "projecting") return;
    let active = true;
    let timer: number | undefined;
    const probe = async () => {
      try {
        const res = await fetch(baseMesh, { headers: { Range: "bytes=0-0" } });
        if (!active) return;
        if (res.ok || res.status === 206) {
          setEarlyMesh(true);
          return;
        }
      } catch {
        /* asset host not ready yet */
      }
      if (active) timer = window.setTimeout(probe, 3000);
    };
    timer = window.setTimeout(probe, 0);
    return () => {
      active = false;
      if (timer) window.clearTimeout(timer);
    };
  }, [job?.id, job?.status, progress?.stage, baseMesh]);

  // A re-projected texture is an optional extra per job; probe before offering it.
  useEffect(() => {
    if (job?.status !== "completed") {
      setProjectedAvailable(false);
      setShowProjected(false);
      return;
    }
    let active = true;
    fetch(projectedProbe, { headers: { Range: "bytes=0-0" } })
      .then((response) => {
        if (active) setProjectedAvailable(response.ok || response.status === 206);
      })
      .catch(() => {
        if (active) setProjectedAvailable(false);
      });
    return () => {
      active = false;
    };
  }, [job?.id, job?.status, projectedProbe]);

  return (
    <main className="min-h-screen page-bg text-slate-100">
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
              <p className="eyebrow mb-3">PIXAL3D · SINGLE IMAGE → 3D</p>
              <h1 className="text-3xl font-black tracking-tight md:text-5xl">
                一张照片 <span className="text-slate-600">→</span>{" "}
                <span className="hero-gradient-text">带 PBR 贴图的 3D 模型</span>
              </h1>
              <p className="mt-3 max-w-2xl text-sm leading-relaxed text-slate-400 md:text-[15px]">
                Pixal3D 直接在 A 机 GPU 上完成形状、贴图与烘焙，输出可下载的 GLB。
                页面显示 ComfyUI 正在执行的节点和采样步数，不是估算进度条。
              </p>
            </div>
            <div className="flex flex-wrap items-center gap-3 text-[11px] text-slate-500">
              {me?.enforce && !user && (
                <Link
                  to="/signup?next=/generate"
                  className="inline-flex items-center gap-1.5 rounded-lg border border-accent/30 bg-accent/10 px-2.5 py-1 text-accent-200 transition-colors hover:bg-accent/15"
                >
                  <Wallet size={12} /> 登录后生成
                </Link>
              )}
              {me?.enforce && user && (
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
                {workerOnline === false ? "队列 Worker 离线" : "GPU 目标 · A 服务器"}
              </span>
            </div>
          </div>

          {user && requireEmailVerify && !user.email_verified && (
            <div className="mt-5 flex flex-wrap items-center gap-3 rounded-xl border border-amber-400/25 bg-amber-400/[.06] px-4 py-3 text-xs text-amber-200">
              <AlertTriangle size={14} />
              <span>请先验证邮箱后再生成：查收注册时发送的验证邮件。</span>
              <button
                type="button"
                className="rounded-md border border-amber-300/30 px-2 py-1 text-[11px] hover:bg-amber-400/10"
                onClick={async () => {
                  const email = user.email ?? "";
                  if (!email) return;
                  try {
                    await api.requestVerification(email);
                    setResendNote("已重新发送");
                  } catch {
                    setResendNote("发送失败，请稍后再试");
                  }
                }}
              >
                重新发送
              </button>
              {resendNote && <span className="text-amber-100/80">{resendNote}</span>}
            </div>
          )}

          {/* step rail */}
          <ol className="mt-7 grid gap-2 sm:grid-cols-3">
            {[
              { n: "01", label: "上传主体照片", done: Boolean(reference || jobId), icon: Sparkles },
              { n: "02", label: "Pixal3D 生成", done: job?.status === "completed", icon: Box },
              {
                n: "03",
                label: "预览 / 下载 GLB",
                done: job?.status === "completed",
                icon: Download,
              },
            ].map((step, i) => (
              <li
                key={step.n}
                className={`flex items-center gap-3 rounded-xl border px-4 py-3 transition ${
                  step.done ? "border-accent/30 bg-accent/[.07]" : "border-white/[.06] bg-white/[.02]"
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
          {/* upload */}
          <Panel>
            <PanelHead title="参考图与质量" icon={<Upload size={15} />} />
            <div className="p-5">
              <div className="flex flex-wrap gap-2">
                {(
                  [
                    ["single", "单张照片"],
                    ["auto", "自动转面图"],
                    ["multiview", "多视图转面图"],
                  ] as const
                ).map(([id, label]) => (
                  <button
                    key={id}
                    type="button"
                    disabled={busy || running}
                    onClick={() => {
                      setMode(id);
                      setReference(null);
                      setError("");
                    }}
                    className={`rounded-lg border px-3 py-1.5 text-xs transition ${
                      mode === id
                        ? "border-accent/60 bg-accent/[.12] text-slate-100"
                        : "border-white/[.08] bg-white/[.02] text-slate-400 hover:bg-white/[.05]"
                    }`}
                  >
                    {label}
                  </button>
                ))}
              </div>
              <p className="mt-3 text-xs leading-relaxed text-slate-400">
                {mode === "single" ? (
                  <>
                    上传主体完整、清晰的单物体照片（每边 ≥256px，≤25 MiB）。手机原图超过 2400 万像素会自动缩小；
                    支持 JPG / PNG / WebP / HEIC / AVIF / JPEG XL。
                  </>
                ) : mode === "auto" ? (
                  <>
                    上传一张照片：保留原图作为正面，用 Stable Virtual Camera 补出左右和背面，拼成 1×4 转面图，
                    再交给多视图模型。转面图约 2–3 分钟，总耗时约 5–10 分钟。生成期间 ComfyUI
                    的模型会临时卸载以腾出显存，下一次生成自动重载。
                  </>
                ) : (
                  <>
                    上传 1×4 转面图：同一物体的四张视图（依次为正面 / 物体右侧 / 背面 / 物体左侧）横向等宽拼成一张，
                    宽度约为高度的 2.4 倍，背景会自动抠除。Pixal3D 的多视图模型会利用多角度信息，贴图更完整。
                  </>
                )}
              </p>
              <input
                id="reference-image"
                type="file"
                accept="image/png,image/jpeg,image/webp,image/heic,image/heif"
                disabled={busy || running}
                className="field mt-3"
                onChange={(event) => {
                  const file = event.currentTarget.files?.[0];
                  if (!file) return;
                  if (file.size > 25 * 1024 * 1024) {
                    setError("参考图不能超过 25 MiB。");
                    return;
                  }
                  setReference(file);
                  setError("");
                }}
              />
              {referenceUrl && (
                <img
                  src={referenceUrl}
                  alt="上传的参考图预览"
                  decoding="async"
                  className="mt-3 max-h-64 rounded-xl object-contain"
                />
              )}

              <div className="mt-4 grid gap-2 sm:grid-cols-3">
                {QUALITIES.map((item) => (
                  <button
                    key={item.id}
                    type="button"
                    onClick={() => setQuality(item.id)}
                    disabled={busy || running}
                    className={`rounded-xl border px-3 py-2.5 text-left transition ${
                      quality === item.id
                        ? "border-accent/60 bg-accent/[.10]"
                        : "border-white/[.08] bg-white/[.02] hover:bg-white/[.05]"
                    }`}
                  >
                    <span className="flex items-center gap-2 text-sm font-medium">
                      {qualityText[item.id]?.label || item.label}
                      {(qualityText[item.id]?.note ?? item.note) && (
                        <span className="rounded bg-white/[.08] px-1.5 py-0.5 text-[10px] text-slate-400">
                          {qualityText[item.id]?.note ?? item.note}
                        </span>
                      )}
                    </span>
                    <span className="mt-1 block text-[11px] leading-relaxed text-slate-500">
                      {qualityText[item.id]?.hint || item.hint}
                    </span>
                  </button>
                ))}
              </div>

              <div className="mt-4 flex flex-wrap items-center gap-3">
                <button
                  type="button"
                  onClick={() => void generate()}
                  disabled={!reference || busy || running}
                  className="btn-primary"
                >
                  {busy ? <Loader2 size={16} className="animate-spin" /> : <Sparkles size={16} />}
                  {busy
                    ? "提交中…"
                    : running
                      ? "生成中…"
                      : noCredits
                        ? "额度不足 · 购买后生成"
                        : mode === "auto"
                          ? "自动转面图生成 3D"
                          : mode === "multiview"
                            ? "用转面图生成 3D"
                            : "生成 3D 模型"}
                </button>
                {job && !running && (
                  <button type="button" onClick={reset} className="btn-ghost">
                    <RefreshCw size={15} /> 重新开始
                  </button>
                )}
                {job && !running && (failed || job.status === "completed") && !isRig && (
                  <button type="button" onClick={() => void retry()} disabled={busy} className="btn-ghost">
                    <RefreshCw size={15} /> {failed ? "用同一张图重试" : "用同一张图重新生成"}
                  </button>
                )}
                {job?.status === "completed" && !isRig && (
                  <button type="button" onClick={() => void rigIt()} disabled={rigBusy} className="btn-ghost">
                    <Sparkles size={15} /> {rigBusy ? "提交中…" : "自动绑定骨骼 + 动画"}
                  </button>
                )}
                <input
                  ref={fileRef}
                  type="file"
                  accept="image/*"
                  className="sr-only"
                  onChange={(event) => {
                    const file = event.currentTarget.files?.[0];
                    event.currentTarget.value = "";
                    if (file) setReference(file);
                  }}
                />
              </div>
            </div>
          </Panel>

          {/* viewer */}
          <Panel>
            <PanelHead
              title="3D 预览"
              icon={<Box size={15} />}
              aside={
                job && job.status !== "completed" && earlyMesh ? (
                  <span className="flex items-center gap-1.5 text-[11px] text-emerald-300">
                    <span className="dot-live" /> 预览已就绪
                  </span>
                ) : job?.status === "completed" ? (
                  <span className="flex items-center gap-2">
                    <span className="num text-slate-500">
                      {lightViewer
                        ? "轻量预览"
                        : showProjected && projectedAvailable
                          ? "重投影贴图"
                          : `完整模型${result?.geometryReport?.fileBytes ? ` · ${fmtBytes(result.geometryReport.fileBytes)}` : ""}`}
                    </span>
                    {projectedAvailable && (
                      <button
                        type="button"
                        className="btn-quiet"
                        onClick={() => setShowProjected((v) => !v)}
                        title="把输入照片重新投影到模型贴图，正面更接近原图"
                      >
                        {showProjected ? "原贴图" : "重投影贴图"}
                      </button>
                    )}
                    <button
                      type="button"
                      className="btn-quiet"
                      onClick={() => setLightViewer((v) => !v)}
                    >
                      {lightViewer ? "看完整模型" : "加载慢？用轻量预览"}
                    </button>
                    {clips.length > 0 && (
                      <>
                        <select
                          value={clipName}
                          onChange={(event) => setClipName(event.target.value)}
                          className="rounded-md border border-white/10 bg-black/40 px-2 py-1 text-xs text-slate-200"
                          title="选择预设动画"
                        >
                          {clips.map((name) => (
                            <option key={name} value={name}>
                              {ANIM_LABELS[name] ?? name}
                            </option>
                          ))}
                        </select>
                        <button
                          type="button"
                          className="btn-quiet"
                          onClick={() => setAnimPlaying((value) => !value)}
                        >
                          {animPlaying ? "暂停动画" : "播放动画"}
                        </button>
                      </>
                    )}
                    <a href={api.meshUrl(job.id, true)} download className="btn-quiet text-sky-300">
                      <Download size={12} /> 预览 GLB
                    </a>
                    {result?.smart && (
                      <a href={api.smartMeshUrl(job.id)} download className="btn-quiet text-emerald-300" title="轻量网格 · 自动 UV 和烘焙贴图">
                        <Download size={12} /> 智能网格
                      </a>
                    )}
                  </span>
                ) : null
              }
            />
            <div className="p-4">
              {viewerReady ? (
                <div className="relative h-[460px] overflow-hidden rounded-xl border border-white/10 bg-black/40">
                  <Canvas
                    dpr={[1, 2]}
                    camera={{ position: [4, 2.6, 5], fov: 42 }}
                    gl={{ antialias: true }}
                    onCreated={({ gl, scene }) => {
                      gl.toneMapping = THREE.ACESFilmicToneMapping;
                      const pmrem = new THREE.PMREMGenerator(gl);
                      scene.environment = pmrem.fromScene(new RoomEnvironment(), 0.04).texture;
                    }}
                  >
                    <ambientLight intensity={0.5} />
                    <directionalLight position={[5, 8, 4]} intensity={1.6} />
                    <Suspense fallback={null}>
                      <Mesh
                        url={viewerUrl}
                        clip={clipName || undefined}
                        playing={animPlaying}
                        onClips={(names) => {
                          setClips((prev) => (prev.join("|") === names.join("|") ? prev : names));
                          if (names.length) setClipName((cur) => cur || names[0]);
                        }}
                      />
                    </Suspense>
                    <OrbitControls makeDefault enablePan={false} />
                  </Canvas>
                  <ViewerLoading />
                  {job && job.status !== "completed" && (
                    <div className="pointer-events-none absolute bottom-3 left-3 rounded-lg border border-emerald-400/30 bg-emerald-400/[.10] px-3 py-1.5 text-[11px] text-emerald-200">
                      预览已就绪 · 正在优化贴图与 LOD
                    </div>
                  )}
                </div>
              ) : (
                <Empty>
                  <div className="flex flex-col items-center gap-3">
                    <Box size={28} className="text-slate-600" />
                    <p>
                      {running
                        ? "生成完成后模型会直接出现在这里，可拖动旋转。"
                        : "上传照片并生成后，这里显示带贴图的 3D 模型。"}
                    </p>
                    {running && (
                      <div className="w-full max-w-sm">
                        <Progress value={percent} animated />
                        <p className="mt-2 text-xs text-slate-500">
                          {statusText}
                          {progress?.elapsedSeconds ? ` · 已用 ${progress.elapsedSeconds}s` : ""}
                        </p>
                      </div>
                    )}
                  </div>
                </Empty>
              )}
            </div>
          </Panel>

          {/* rig result */}
          {job?.status === "completed" && isRig && (
            <Panel>
              <PanelHead title="骨骼与动画" icon={<Box size={15} className="text-emerald-400" />} />
              <div className="grid gap-2.5 p-4 sm:grid-cols-3">
                <Stat label="骨骼数" value={String((result as unknown as { bones?: number })?.bones ?? "—")} />
                <Stat label="预设动画" value={`${clips.length || (result as unknown as { animations?: string[] })?.animations?.length || 0} 个`} />
                <Stat label="GLB 体积" value={fmtBytes((result as unknown as { bytes?: number })?.bytes)} />
              </div>
              <div className="flex flex-wrap items-center gap-3 border-t border-white/[.06] px-4 py-3.5">
                <a href={`/api/jobs/${job.id}/mesh`} download className="btn-primary">
                  <Download size={15} /> 下载带动画的 GLB
                </a>
                <Link to="/jobs" className="ml-auto btn-quiet">
                  在任务列表中查看 <ArrowRight size={13} />
                </Link>
              </div>
            </Panel>
          )}

          {/* result */}
          {job?.status === "completed" && !isRig && (
            <Panel>
              <PanelHead
                title="交付结果"
                icon={<CheckCircle2 size={15} className="text-emerald-400" />}
                aside={
                  <Badge
                    tone={result?.qualityStatus === "texture_check_failed" || result?.qualityStatus === "needs_review" ? "amber" : "emerald"}
                  >
                    {result?.qualityStatus === "verified"
                      ? "参考视角贴图通过"
                      : result?.qualityStatus === "texture_check_failed"
                        ? "已生成 · 保留原贴图"
                        : result?.qualityStatus === "needs_review"
                          ? result?.projection?.accepted
                            ? "参考视角贴图通过"
                            : "已生成"
                          : result?.qualityStatus === "completed"
                            ? "已生成"
                            : (result?.qualityStatus ?? "已生成")}
                  </Badge>
                }
              />
              <div className="grid gap-2.5 p-4 sm:grid-cols-3">
                <Stat
                  label="三角面"
                  value={result?.geometryReport?.triangles?.toLocaleString() ?? "—"}
                />
                <Stat label="顶点" value={result?.geometryReport?.vertices?.toLocaleString() ?? "—"} />
                <Stat
                  label="GLB 体积"
                  value={fmtBytes(result?.geometryReport?.fileBytes ?? result?.pixal?.bytes)}
                  hint={
                    result?.pixal?.previewBytes
                      ? `预览 ${fmtBytes(result.pixal.previewBytes)}`
                      : undefined
                  }
                />
                <Stat
                  label="质量档位"
                  value={result?.pixal?.quality ?? "—"}
                  hint={result?.pixal?.texture ? `贴图 ${result.pixal.texture}px` : undefined}
                />
                <Stat
                  label="网格预算"
                  value={result?.pixal?.faces ? result.pixal.faces.toLocaleString() : "—"}
                  hint="生成时的目标面数"
                />
                <Stat
                  label="输入"
                  value={
                    job.request_key.startsWith("pixal-auto-v1:")
                      ? "1 张照片 · 自动转面图"
                      : job.request_key.startsWith("pixal-mv-v1:")
                        ? "1×4 转面图"
                        : "1 张照片"
                  }
                  hint={
                    job.request_key.startsWith("pixal-auto-v1:")
                      ? "SEVA + Pixal3D 多视图"
                      : job.request_key.startsWith("pixal-mv-v1:")
                        ? "Pixal3D 多视图模型"
                        : "Pixal3D 单图生成"
                  }
                />
                <Stat
                  label="耗时"
                  value={
                    result?.pixal?.seconds
                      ? `${Math.round(result.pixal.seconds)}s`
                      : result?.elapsedSeconds
                        ? `${result.elapsedSeconds}s`
                        : "—"
                  }
                />
              </div>
              {result?.projection?.accepted === true ? (
                <p className="border-t border-white/[.06] px-4 py-2.5 text-[11px] leading-relaxed text-emerald-200/80">
                  已把原图重投影到贴图：相机拟合 IoU {result.projection.iou?.toFixed(3) ?? "—"}，
                  与原图色差 {result.projection.mae_original?.toFixed(3) ?? "—"} →{" "}
                  {result.projection.mae_projected?.toFixed(3) ?? "—"}。用预览右上角「重投影贴图」切换对比。请旋转检查背面和侧面，完整 GLB 保留原贴图。
                </p>
              ) : null}
              <div className="flex flex-wrap items-center gap-3 border-t border-white/[.06] px-4 py-3.5">
                <a href={`/api/jobs/${job.id}/export`} download className="btn-primary">
                  <Download size={15} /> 下载完整 GLB
                </a>
                {result?.smart && (
                  <a href={api.smartMeshUrl(job.id)} download className="btn-ghost">
                    <Download size={15} /> 智能网格 GLB（{result.smart.topology === "voxel" ? "细节版 · " : ""}{result.smart.faces?.toLocaleString()} 面）
                  </a>
                )}
                <Link to={`/embed/${job.id}`} className="btn-ghost">
                  <ExternalLink size={15} /> 打开独立预览
                </Link>
                <Link to={`/studio?add=${job.id}`} className="btn-ghost">
                  <Box size={15} /> 加入工作台场景
                </Link>
                <Link to="/jobs" className="ml-auto btn-quiet">
                  在任务列表中查看 <ArrowRight size={13} />
                </Link>
              </div>
            </Panel>
          )}

          {workerOnline === false && (
            <div
              role="alert"
              className="flex items-start gap-2.5 rounded-xl border border-amber-400/25 bg-amber-400/[.08] px-4 py-3 text-sm text-amber-100"
            >
              <AlertTriangle size={16} className="mt-0.5 shrink-0" />
              <div>队列 Worker 当前离线。提交会被拒绝，不会静默排队。</div>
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
              <button type="button" className="btn-quiet" onClick={reset}>
                <X size={13} /> 关闭
              </button>
            </div>
          )}

          {notice && (
            <div className="flex items-start gap-2.5 rounded-xl border border-amber-400/25 bg-amber-400/[.07] px-4 py-3 text-sm text-amber-100">
              <Info size={16} className="mt-0.5 shrink-0" />
              <span className="break-words">{notice}</span>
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

          {/* remote log */}
          {jobId && (
            <Panel>
              <PanelHead
                title={
                  <span className="inline-flex items-center gap-2">
                    远程执行日志
                    <span
                      className={`h-1.5 w-1.5 rounded-full ${
                        log?.status === "running"
                          ? "bg-sky-400"
                          : log?.status === "failed"
                            ? "bg-rose-400"
                            : "bg-slate-600"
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
                      onClick={() => void api.jobLog(jobId, 400).then(setLog).catch(() => {})}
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
                    className="max-h-80 overflow-auto whitespace-pre-wrap break-words px-4 py-3 font-mono text-[11px] leading-relaxed text-emerald-200/85"
                  >
                    {shownLog}
                  </pre>
                ) : (
                  <p className="px-4 py-6 text-sm text-slate-500">
                    {errorsOnly ? "没有匹配的错误行。" : "尚无远端日志。Worker 领取任务后，ComfyUI 的执行节点会逐行写到这里。"}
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
              aside={<Badge tone={statusTone}>{job?.status ?? (reference ? "ready" : "idle")}</Badge>}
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
                {job?.status === "running" && progress?.nodeCount ? (
                  <p className="mt-2 text-[11px] text-slate-500">
                    节点 {progress.nodeIndex ?? 0}/{progress.nodeCount}
                    {progress.step ? ` · 采样 ${progress.step}/${progress.steps ?? "?"} 步` : ""}
                  </p>
                ) : null}
              </div>

              <div className="hairline" />

              <ol className="space-y-1.5">
                {stages.map(([key, label], index) => {
                  const active =
                    job?.status === "running" && index === Math.max(0, stageIndex);
                  const done = job?.status === "completed" || (stageIndex > index && job?.status === "running");
                  const broke = failed && index === Math.max(0, stageIndex);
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
            <PanelHead title="关于 Pixal3D" icon={<Info size={14} />} />
            <div className="space-y-2.5 p-4 text-[12px] leading-relaxed text-slate-400">
              <p>
                <span className="text-slate-200">真实进度</span>：GPU Worker 订阅 ComfyUI 的
                websocket，上报当前执行节点和采样步数，页面每 2 秒刷新一次。
              </p>
              <p>
                <span className="text-slate-200">输出</span>：带 PBR 贴图的 GLB，预览用 LOD
                与完整模型分开下载，加入工作台后可直接摆放到场景。
              </p>
              <p>
                <span className="text-slate-200">质量档位</span>：快速/标准/高清改变采样步数、
                面数与贴图分辨率，耗时取决于 GPU 负载。
              </p>
            </div>
          </Panel>
        </aside>
      </div>

      <PayModal open={payOpen} onClose={() => setPayOpen(false)} onPaid={() => billingChanged()} />
    </main>
  );
}
