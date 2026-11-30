import { Suspense, useEffect, useRef, useState } from "react";
import { Canvas, useFrame } from "@react-three/fiber";
import { OrbitControls, useGLTF, useProgress } from "@react-three/drei";
import * as THREE from "three";
import { RoomEnvironment } from "three/examples/jsm/environments/RoomEnvironment.js";
import { Link, useParams } from "react-router-dom";
import { AlertTriangle, ArrowLeft, Download, ExternalLink, Pause, Play } from "lucide-react";
import { api, parseProgress, parseResult, type Job } from "../api";
import { Brand } from "../components/Nav";
import { Badge } from "../components/ui";

function Model({ url, spin }: { url: string; spin: boolean }) {
  const gltf = useGLTF(url);
  const ref = useRef<THREE.Group>(null);
  useEffect(() => {
    const g = ref.current;
    if (!g) return;
    const box = new THREE.Box3().setFromObject(g);
    const c = box.getCenter(new THREE.Vector3());
    const size = box.getSize(new THREE.Vector3()).length() || 1;
    const scale = 8 / size;
    g.scale.setScalar(scale);
    g.position.copy(c).multiplyScalar(-scale);
  }, [gltf]);
  useFrame((_, d) => {
    if (spin && ref.current) ref.current.rotation.y += d * 0.3;
  });
  return (
    <group ref={ref}>
      <primitive object={gltf.scene} />
    </group>
  );
}

function LoadingVeil() {
  const { progress, active } = useProgress();
  if (!active && progress >= 100) return null;
  return (
    <div className="pointer-events-none absolute inset-0 z-10 grid place-items-center bg-charcoal/70 backdrop-blur-sm">
      <div className="w-64 text-center">
        <div className="mb-3 text-sm text-slate-300">正在加载 3D 模型…</div>
        <div className="h-1 overflow-hidden rounded-full bg-white/10">
          <div className="h-full accent-gradient transition-all" style={{ width: `${Math.max(4, progress)}%` }} />
        </div>
        <div className="mt-2 font-mono text-[11px] text-slate-500">{Math.round(progress)}%</div>
      </div>
    </div>
  );
}

export default function EmbedView() {
  const { jobId } = useParams();
  const [spin, setSpin] = useState(true);
  const [job, setJob] = useState<Job | null>(null);
  const [error, setError] = useState("");

  useEffect(() => {
    if (!jobId) return;
    let active = true;
    api
      .job(jobId)
      .then((next) => {
        if (active) setJob(next);
      })
      .catch((err) => {
        if (active) setError(err instanceof Error ? err.message : "无法读取任务。");
      });
    return () => {
      active = false;
    };
  }, [jobId]);

  const result = parseResult(job);
  const progress = parseProgress(job);
  const ready = job?.status === "completed";
  const g = result?.geometryReport;

  if (error || (job && !ready)) {
    return (
      <div className="grid min-h-screen place-items-center bg-charcoal px-6 text-slate-200">
        <div className="max-w-md text-center">
          <AlertTriangle size={28} className="mx-auto mb-4 text-amber-300" />
          <h1 className="text-xl font-bold">
            {error ? "无法打开这个模型" : "模型还没有准备好"}
          </h1>
          <p className="mt-2 text-sm leading-relaxed text-slate-400">
            {error
              ? error
              : `当前状态：${job?.status}${progress?.stage ? ` · ${progress.stage}` : ""}。重建完成后这里会自动显示 3D 模型。`}
          </p>
          <div className="mt-6 flex justify-center gap-3">
            <Link to={jobId ? `/generate?job=${jobId}` : "/generate"} className="btn-primary">
              查看任务进度
            </Link>
            <Link to="/jobs" className="btn-ghost">
              任务列表
            </Link>
          </div>
        </div>
      </div>
    );
  }

  return (
    <div className="relative h-screen w-screen overflow-hidden bg-charcoal">
      {ready ? (
        <>
          <Canvas
            dpr={[1, 2]}
            camera={{ position: [5, 3.5, 6], fov: 42 }}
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
              <Model url={api.meshUrl(jobId ?? "", true)} spin={spin} />
            </Suspense>
            <OrbitControls makeDefault enableDamping autoRotate={false} />
          </Canvas>
          <LoadingVeil />
        </>
      ) : (
        <div className="grid h-full place-items-center text-sm text-slate-500">正在读取任务…</div>
      )}

      {/* top bar */}
      <div className="pointer-events-none absolute inset-x-0 top-0 z-20 flex items-start justify-between gap-3 p-4">
        <Link
          to="/"
          className="pointer-events-auto rounded-xl border border-white/10 bg-charcoal/70 px-3 py-2 backdrop-blur-md transition-colors hover:bg-charcoal/90"
        >
          <Brand compact />
        </Link>
        <div className="pointer-events-auto flex flex-wrap items-center justify-end gap-2">
          <Badge tone={result?.qualityStatus === "needs_review" ? "amber" : "emerald"}>
            {result?.qualityStatus ?? "3D 预览"}
          </Badge>
          <button type="button" onClick={() => setSpin((v) => !v)} className="btn-ghost !px-3 !py-1.5 text-xs">
            {spin ? <Pause size={13} /> : <Play size={13} />}
            {spin ? "暂停自转" : "开始自转"}
          </button>
          <a href={api.meshUrl(jobId ?? "")} download className="btn-ghost !px-3 !py-1.5 text-xs">
            <Download size={13} /> GLB
          </a>
          <Link to={jobId ? `/generate?job=${jobId}` : "/generate"} className="btn-primary !px-3 !py-1.5 text-xs">
            <ExternalLink size={13} /> 生成页
          </Link>
        </div>
      </div>

      {/* bottom bar */}
      <div className="pointer-events-none absolute inset-x-0 bottom-0 z-20 flex flex-wrap items-end justify-between gap-3 p-4">
        <div className="flex flex-wrap items-center gap-2">
          {g?.triangles != null && (
            <span className="rounded-lg border border-white/10 bg-charcoal/70 px-2.5 py-1.5 font-mono text-[11px] text-slate-300 backdrop-blur-md">
              {(g.triangles / 1e6).toFixed(2)}M 三角面
            </span>
          )}
          {g?.uvTriangles && g?.triangles && (
            <span className="rounded-lg border border-white/10 bg-charcoal/70 px-2.5 py-1.5 font-mono text-[11px] text-emerald-300 backdrop-blur-md">
              UV {Math.round((g.uvTriangles / g.triangles) * 100)}%
            </span>
          )}
          {g?.fileBytes ? (
            <span className="rounded-lg border border-white/10 bg-charcoal/70 px-2.5 py-1.5 font-mono text-[11px] text-slate-300 backdrop-blur-md">
              {(g.fileBytes / 1024 / 1024).toFixed(1)} MB
            </span>
          ) : null}
        </div>
        <div className="flex items-center gap-3 text-[11px] text-slate-500">
          <span className="rounded-lg bg-charcoal/70 px-2.5 py-1.5 backdrop-blur-md">拖动旋转 · 滚轮缩放</span>
          <Link to="/jobs" className="rounded-lg bg-charcoal/70 px-2.5 py-1.5 backdrop-blur-md transition-colors hover:text-slate-300">
            <span className="inline-flex items-center gap-1">
              <ArrowLeft size={11} /> 任务列表
            </span>
          </Link>
        </div>
      </div>
    </div>
  );
}
