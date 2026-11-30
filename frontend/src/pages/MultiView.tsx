import { Suspense, useEffect, useRef, useState } from "react";
import { Link, useSearchParams } from "react-router-dom";
import { Canvas, useFrame } from "@react-three/fiber";
import { OrbitControls, useGLTF } from "@react-three/drei";
import * as THREE from "three";
import { RoomEnvironment } from "three/examples/jsm/environments/RoomEnvironment.js";
import { ArrowLeft, Box, Download, Images, RefreshCw, Upload, Loader2, ExternalLink } from "lucide-react";
import { api, type Job, type SevaRun } from "../api";

/** Frames the model in view regardless of its reconstruction scale. */
function Mesh({ url, spin }: { url: string; spin: boolean }) {
  const gltf = useGLTF(url);
  const ref = useRef<THREE.Group>(null);
  useEffect(() => {
    const group = ref.current;
    if (!group) return;
    const box = new THREE.Box3().setFromObject(group);
    const center = box.getCenter(new THREE.Vector3());
    const size = box.getSize(new THREE.Vector3()).length() || 1;
    const scale = 8 / size;
    group.scale.setScalar(scale);
    group.position.copy(center).multiplyScalar(-scale);
  }, [gltf]);
  useFrame((_, delta) => {
    if (spin && ref.current) ref.current.rotation.y += delta * 0.3;
  });
  return (
    <group ref={ref}>
      <primitive object={gltf.scene} />
    </group>
  );
}

/** Anchor image plus the camera-consistent views generated from it. */
export default function MultiView() {
  const [params, setParams] = useSearchParams();
  const selected = params.get("run");
  const [runs, setRuns] = useState<SevaRun[] | null>(null);
  const [error, setError] = useState("");
  const [zoom, setZoom] = useState<string | null>(null);
  const [spin, setSpin] = useState(true);
  const [cursor, setCursor] = useState(0);
  const [compareAnchor, setCompareAnchor] = useState(true);
  const [upload, setUpload] = useState<File | null>(null);
  const [job, setJob] = useState<Job | null>(null);
  const [busy, setBusy] = useState(false);
  const [jobError, setJobError] = useState("");
  const jobId = params.get("job");

  async function load() {
    try {
      const all = await api.sevaRuns();
      setRuns(all);
      setError("");
      if (!selected && !jobId && all.length) {
        const baseline = all.find((item) => item.id === "tune-win10-40" && item.frameCount === 24);
        const candidates = all.filter((item) => item.run?.profile === "single-40-576-w10-v1" && item.frameCount === 24);
        const current = candidates[candidates.length - 1];
        setParams({ run: (current ?? baseline ?? all[all.length - 1]).id }, { replace: true });
      }
    } catch (err) {
      setError(err instanceof Error ? err.message : "无法读取多视角结果。");
    }
  }

  useEffect(() => { void load(); }, []);

  useEffect(() => {
    if (!jobId) { setJob(null); return; }
    let active = true;
    let timer: number | undefined;
    const poll = async () => {
      try {
        const next = await api.job(jobId);
        if (!active) return;
        setJob(next);
        if (next.status === "queued" || next.status === "running") {
          timer = window.setTimeout(poll, 3000);
        } else {
          void load();
        }
      } catch (err) {
        if (!active) return;
        setJobError(err instanceof Error ? err.message : "读取任务状态失败。");
        timer = window.setTimeout(poll, 5000);
      }
    };
    void poll();
    return () => { active = false; window.clearTimeout(timer); };
  }, [jobId]);

  async function submitPhoto() {
    if (!upload || busy) return;
    setBusy(true); setJobError("");
    try {
      const next = await api.submitSevaJob(upload);
      setJob(next);
      setParams({ run: next.id, job: next.id }, { replace: true });
    } catch (err) {
      setJobError(err instanceof Error ? err.message : "提交单图重建失败。");
    } finally { setBusy(false); }
  }

  // A run that is still generating on the GPU host grows its frame count; keep
  // polling until run.json lands, which is written only after it finishes.
  useEffect(() => {
    const run = runs?.find((item) => item.id === selected);
    if (!runs || (run && run.run?.seconds && job?.status !== "running" && job?.status !== "queued")) return;
    const timer = window.setTimeout(() => void load(), 5000);
    return () => window.clearTimeout(timer);
  }, [runs, selected, job?.status]);

  const run = runs?.find((item) => item.id === selected) ?? null;

  return (
    <main className="min-h-screen bg-charcoal px-5 py-8 text-slate-100 md:px-10">
      <div className="mx-auto max-w-7xl">
        <Link to="/generate" className="inline-flex items-center gap-2 text-sm text-slate-400 hover:text-white">
          <ArrowLeft size={16} /> 返回提示词生成
        </Link>
        <div className="mt-8 flex flex-wrap items-end justify-between gap-4">
          <div>
            <h1 className="text-4xl font-semibold tracking-tight md:text-5xl">多视角生成结果</h1>
            <p className="mt-3 max-w-3xl text-slate-400">
              新任务使用短边 576px、单段 40° 轨迹生成 24 张视角。更宽的弧可能出现身体重影，40° 也不保证所有输入逐帧无瑕疵；COLMAP 质量门控未通过时会停止稠密阶段，避免输出破碎网格被误当成成品。
            </p>
          </div>
          <button type="button" onClick={() => void load()}
            className="inline-flex items-center gap-2 rounded-lg bg-white/10 px-4 py-2.5 text-sm hover:bg-white/20">
            <RefreshCw size={15} /> 刷新
          </button>
        </div>

        <section className="glass mt-7 rounded-2xl p-5">
          <h2 className="text-lg font-medium">单张图片生成 3D</h2>
          <p className="mt-1 text-sm text-slate-400">上传清晰主体图，A 服务器生成 24 张短边 576px 的视角（单段 40°，含参考机位），再执行 COLMAP + OpenMVS。视角生成约数分钟，重建时间取决于 SfM 与磁盘条件；低质量相机解会被拦截。</p>
          <div className="mt-4 flex flex-wrap items-center gap-3">
            <input type="file" accept="image/*" onChange={(event) => setUpload(event.currentTarget.files?.[0] ?? null)}
              className="max-w-full text-sm text-slate-300 file:mr-3 file:rounded-lg file:border-0 file:bg-white/10 file:px-3 file:py-2 file:text-slate-200" />
            <button type="button" disabled={!upload || busy || job?.status === "running" || job?.status === "queued"}
              onClick={() => void submitPhoto()}
              className="inline-flex items-center gap-2 rounded-lg bg-accent px-4 py-2.5 text-sm font-medium text-white disabled:opacity-40">
              {busy || job?.status === "running" || job?.status === "queued"
                ? <Loader2 size={15} className="animate-spin" /> : <Upload size={15} />}
              {busy ? "提交中…" : "生成 25 视角并重建"}
            </button>
            {job && <span className="text-sm text-slate-300">任务 {job.status} · {(() => { try { return JSON.parse(job.progress ?? "{}").stage ?? "排队"; } catch { return "排队"; } })()}</span>}
            {job && job.status === "completed" && <Link to={`/embed/${job.id}`} className="text-sm text-sky-300 hover:underline"><ExternalLink size={14} className="mr-1 inline" />3D 预览</Link>}
          </div>
          {jobError && <p role="alert" className="mt-3 text-sm text-rose-300">{jobError}</p>}
          {job?.status === "failed" && <p role="alert" className="mt-3 text-sm text-rose-300">{job.error}</p>}
          {job?.status === "running" && (
            <div className="mt-4 rounded-lg bg-black/20 p-3 text-sm text-slate-300">
              <div>{JSON.parse(job.progress ?? "{}")?.stage === "seva" ? "SEVA 正在生成多视角（约数分钟）" : `重建阶段：${JSON.parse(job.progress ?? "{}")?.stage ?? "准备中"}`}</div>
              <pre className="mt-2 max-h-40 overflow-auto whitespace-pre-wrap text-xs text-emerald-200/80">{JSON.parse(job.progress ?? "{}")?.logTail ?? "等待 A 机进度日志…"}</pre>
            </div>
          )}
        </section>

        {error && <p role="alert" className="mt-6 text-sm text-rose-300">{error}</p>}

        {runs && runs.length > 1 && (
          <div className="mt-6 flex flex-wrap gap-2">
            {runs.map((item) => (
              <button key={item.id} type="button" onClick={() => setParams({ run: item.id }, { replace: true })}
                className={`rounded-lg px-3 py-1.5 text-sm ${item.id === selected
                  ? "bg-accent/20 text-white ring-1 ring-accent/50" : "bg-white/5 text-slate-300 hover:bg-white/10"}`}>
                {item.id} · {item.frameCount} 张
              </button>
            ))}
          </div>
        )}

        {runs && !runs.length && (
          <p className="mt-10 text-slate-400">
            还没有多视角结果。生成完成后会出现在这里。
          </p>
        )}

        {run && (
          <>
            {(run.run?.orbit_degrees ?? 0) > 40 && (
              <p role="status" className="mt-8 rounded-xl border border-amber-400/30 p-4 text-sm text-amber-200">
                当前是 {run.run?.orbit_degrees}° 的历史或实验结果，可能有身体重影。新的 40° 设置不会修复已经生成的图片。
                {runs?.some((item) => item.id === "tune-win10-40" && item.frameCount === 24) && (
                  <button type="button" className="ml-2 underline" onClick={() => setParams({ run: "tune-win10-40" })}>查看 40° 基线</button>
                )}
              </p>
            )}
            <section aria-label="运行信息" className="glass mt-8 grid gap-4 rounded-2xl p-5 sm:grid-cols-4">
              <Stat label="生成视角" value={`${run.frameCount} 张`} />
              <Stat label="耗时" value={run.run?.seconds ? `${run.run.seconds} 秒` : "生成中…"} />
              <Stat label="显存峰值" value={run.run?.vram_peak_gb ? `${run.run.vram_peak_gb} GB` : "—"} />
              <Stat label="GPU" value={run.run?.gpu ?? "—"} />
            </section>

            {run.anchorUrl && (
              <section aria-label="参考图" className="mt-8">
                <h2 className="text-lg font-medium">参考图</h2>
                <p className="mt-1 text-sm text-slate-400">文生图产出的锚点图，整条相机轨迹由它推出。</p>
                <figure className="mt-3 max-w-md overflow-hidden rounded-xl border border-accent/40 bg-white/[0.03]">
                  <button type="button" onClick={() => setZoom(run.anchorUrl!)} className="block w-full">
                    <img src={run.anchorUrl} alt="参考图" className="w-full object-contain" />
                  </button>
                  <figcaption className="border-t border-white/10 px-3 py-2.5 text-sm text-accent">参考图（输入）</figcaption>
                </figure>
              </section>
            )}

            {run.videoUrl && (
              <section aria-label="环绕视频" className="mt-10">
                <h2 className="text-lg font-medium">环绕视频</h2>
                <p className="mt-1 text-sm text-slate-400">
                  模型导出的轨迹视频（和上面 {run.frameCount} 张图同源，{run.run?.frame_width ?? "?"}×{run.run?.frame_height ?? "?"}）。
                  连续播放时场景漂移比看静态图明显得多：注意地面和背景是否在变。
                </p>
                <div className="mt-3 flex flex-wrap gap-4">
                  <figure className="w-full max-w-md">
                    <video src={run.videoUrl} controls loop muted playsInline
                      className="w-full rounded-xl border border-white/10 bg-black" />
                    <figcaption className="mt-2 text-xs text-slate-500">生成的环绕轨迹</figcaption>
                  </figure>
                  {run.inputVideoUrl && (
                    <figure className="w-full max-w-md">
                      <video src={run.inputVideoUrl} controls loop muted playsInline
                        className="w-full rounded-xl border border-white/10 bg-black" />
                      <figcaption className="mt-2 text-xs text-slate-500">输入（参考图静止帧）</figcaption>
                    </figure>
                  )}
                </div>
              </section>
            )}

            <section aria-label="逐帧对比" className="mt-10">
              <h2 className="text-lg font-medium">逐帧对比</h2>
              <p className="mt-1 text-sm text-slate-400">
                拖动滑块逐张查看。左边固定为参考图，右边是当前帧，用于定位从第几张开始偏离。
              </p>
              <div className="mt-3 flex items-center gap-4">
                <input type="range" min={0} max={Math.max(0, run.frameCount - 1)} value={cursor}
                  onChange={(event) => setCursor(Number(event.target.value))}
                  aria-label="选择帧" className="w-full max-w-xl" />
                <span className="shrink-0 font-mono text-sm text-slate-300">
                  #{String(run.frames[cursor]?.index ?? 0).padStart(3, "0")} / {run.frameCount - 1}
                </span>
                <label className="shrink-0 text-sm text-slate-400">
                  <input type="checkbox" checked={compareAnchor} className="mr-1.5"
                    onChange={(event) => setCompareAnchor(event.target.checked)} />
                  对照参考图
                </label>
              </div>
              <div className={`mt-3 grid gap-3 ${compareAnchor && run.anchorUrl ? "sm:grid-cols-2" : ""}`}>
                {compareAnchor && run.anchorUrl && (
                  <figure className="overflow-hidden rounded-xl border border-accent/40 bg-white/[0.03]">
                    <img src={run.anchorUrl} alt="参考图" className="w-full object-contain" />
                    <figcaption className="border-t border-white/10 px-3 py-2 text-sm text-accent">参考图</figcaption>
                  </figure>
                )}
                {run.frames[cursor] && (
                  <figure className="overflow-hidden rounded-xl border border-white/10 bg-white/[0.03]">
                    <img src={run.frames[cursor].url} alt={`视角 ${run.frames[cursor].index}`}
                      className="w-full object-contain" />
                    <figcaption className="border-t border-white/10 px-3 py-2 text-sm text-slate-300">
                      第 {run.frames[cursor].index} 帧
                    </figcaption>
                  </figure>
                )}
              </div>
            </section>

            <section aria-label="生成视角" className="mt-10">
              <h2 className="text-lg font-medium">生成的 {run.frameCount} 个视角</h2>
              <p className="mt-1 text-sm text-slate-400">按相机轨迹顺序排列，点击任意图放大。</p>
              <div className="mt-4 grid grid-cols-2 gap-3 sm:grid-cols-3 lg:grid-cols-6">
                {run.frames.map((frame) => (
                  <figure key={frame.index} className="overflow-hidden rounded-xl border border-white/10 bg-white/[0.03]">
                    <button type="button" onClick={() => setZoom(frame.url)} className="block w-full">
                      <img src={frame.url} alt={`视角 ${frame.index}`} loading="lazy"
                        className="aspect-square w-full object-contain" />
                    </button>
                    <figcaption className="border-t border-white/10 px-2 py-1.5 text-center text-xs text-slate-400">
                      #{String(frame.index).padStart(3, "0")}
                    </figcaption>
                  </figure>
                ))}
              </div>
            </section>

            {run.meshUrl && (
              <section aria-label="重建模型" className="mt-12">
                <div className="flex flex-wrap items-end justify-between gap-3">
                  <div>
                    <h2 className="text-lg font-medium">OpenMVS 重建结果</h2>
                    <p className="mt-1 text-sm text-slate-400">
                      由上面这些视角经 COLMAP 标定、OpenMVS 稠密重建与贴图烘焙生成。拖动可旋转。
                    </p>
                  </div>
                  <div className="flex items-center gap-3">
                    <button type="button" onClick={() => setSpin((on) => !on)}
                      className="rounded-lg bg-white/10 px-3 py-2 text-sm hover:bg-white/20">
                      {spin ? "暂停自转" : "开始自转"}
                    </button>
                    <a href={run.meshUrl} download className="inline-flex items-center gap-1.5 text-sm text-sky-300 hover:underline">
                      <Download size={15} /> 下载 GLB
                    </a>
                  </div>
                </div>

                <div className="mt-4 h-[520px] overflow-hidden rounded-2xl border border-white/10 bg-black/40">
                  <Canvas dpr={[1, 2]} camera={{ position: [5, 3.5, 6], fov: 42 }} gl={{ antialias: true }}
                    onCreated={({ gl, scene }) => {
                      gl.toneMapping = THREE.ACESFilmicToneMapping;
                      const pmrem = new THREE.PMREMGenerator(gl);
                      scene.environment = pmrem.fromScene(new RoomEnvironment(), 0.04).texture;
                    }}>
                    <ambientLight intensity={0.5} />
                    <directionalLight position={[5, 8, 4]} intensity={1.6} />
                    <Suspense fallback={null}>
                      <Mesh url={api.previewMeshUrl(run.meshUrl)} spin={spin} />
                    </Suspense>
                    <OrbitControls makeDefault enableDamping />
                  </Canvas>
                </div>

                <div className="glass mt-4 grid gap-4 rounded-2xl p-5 sm:grid-cols-3 lg:grid-cols-6">
                  <Stat label="注册视图"
                    value={run.sfm?.registeredImages != null
                      ? `${run.sfm.registeredImages}/${run.sfm.inputImages ?? run.frameCount}` : "—"} />
                  <Stat label="三角面" value={run.geometry?.triangles?.toLocaleString() ?? "—"} />
                  <Stat label="UV 覆盖"
                    value={run.geometry?.triangles
                      ? `${Math.round(((run.geometry.uvTriangles ?? 0) / run.geometry.triangles) * 100)}%` : "—"} />
                  <Stat label="退化面" value={run.geometry?.degenerateTriangles?.toLocaleString() ?? "—"} />
                  <Stat label="重投影误差"
                    value={run.sfm?.meanReprojectionErrorPx != null
                      ? `${run.sfm.meanReprojectionErrorPx.toFixed(2)} px` : "—"} />
                  <Stat label="文件大小"
                    value={run.meshBytes ? `${(run.meshBytes / 1024 / 1024).toFixed(1)} MB` : "—"} />
                </div>
                {run.geometry?.issues && (
                  <p className={`mt-3 text-sm ${run.geometry.issues.length ? "text-amber-300" : "text-emerald-300"}`}>
                    {run.geometry.issues.length
                      ? `几何检查发现问题：${run.geometry.issues.join("、")}`
                      : "几何检查通过：UV 完整、无退化面、顶点有限。尺度与朝向仍需标定。"}
                  </p>
                )}
              </section>
            )}

            {!run.meshUrl && (
              <section className="mt-12 rounded-2xl border border-white/10 bg-white/[0.03] p-6">
                <div className="flex items-center gap-2 text-slate-300">
                  <Box size={18} /> 这组视角还没有重建结果。
                </div>
              </section>
            )}
          </>
        )}

        {!runs && !error && (
          <div className="mt-10 flex items-center gap-2 text-slate-400">
            <Images size={18} /> 正在读取…
          </div>
        )}
      </div>

      {zoom && (
        <div role="dialog" aria-label="放大查看" onClick={() => setZoom(null)}
          className="fixed inset-0 z-50 grid place-items-center bg-black/80 p-6">
          <img src={zoom} alt="放大视图" className="max-h-full max-w-full object-contain" />
        </div>
      )}
    </main>
  );
}

function Stat({ label, value }: { label: string; value: string }) {
  return (
    <div>
      <div className="text-xs uppercase tracking-wide text-slate-500">{label}</div>
      <div className="mt-1 text-sm text-slate-200">{value}</div>
    </div>
  );
}
