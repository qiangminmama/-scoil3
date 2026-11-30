import { Suspense, useEffect, useRef, useState } from "react";
import { Link } from "react-router-dom";
import { Canvas, useFrame, useLoader } from "@react-three/fiber";
import { OrbitControls, useProgress } from "@react-three/drei";
import * as THREE from "three";
import { RoomEnvironment } from "three/examples/jsm/environments/RoomEnvironment.js";
import { GLTFLoader } from "three/examples/jsm/loaders/GLTFLoader.js";
import {
  ArrowRight,
  CheckCircle2,
  Cloud,
  Cpu,
  Camera,
  PackageCheck,
  ScanLine,
  Boxes,
  Container,
} from "lucide-react";
import Nav from "../components/Nav";
import Footer from "../components/Footer";
import Reveal from "../components/Reveal";
import { api, parseResult, type Job } from "../api";
import { useI18n } from "../i18n";

/* ---------- hero 3D ---------- */

const HERO_MODEL = api.meshUrl("e75bbb3b908c4b5f89780137ebb10229", true);

function HeroMesh() {
  const gltf = useLoader(GLTFLoader, HERO_MODEL);
  const group = useRef<THREE.Group>(null);
  const inner = useRef<THREE.Group>(null);

  useEffect(() => {
    const obj = inner.current;
    if (!obj) return;
    const box = new THREE.Box3().setFromObject(obj);
    const size = box.getSize(new THREE.Vector3()).length() || 1;
    const center = box.getCenter(new THREE.Vector3());
    obj.position.sub(center);
    obj.scale.setScalar(6 / size);
  }, [gltf]);

  useFrame((_, delta) => {
    if (group.current) group.current.rotation.y += delta * 0.35;
  });

  return (
    <group ref={group}>
      <group ref={inner}>
        <primitive object={gltf.scene} />
      </group>
    </group>
  );
}

function HeroCanvas() {
  const { progress, item } = useProgress();
  const { t } = useI18n();
  return (
    <div className="relative rounded-3xl overflow-hidden border border-white/10 bg-charcoal-surface/60 aspect-[4/3] shadow-glow-soft">
      <Canvas
        dpr={[1, 1.5]}
        camera={{ position: [5, 3.5, 6], fov: 42 }}
        gl={{ antialias: true, alpha: true }}
        onCreated={({ gl, scene }) => {
          gl.toneMapping = THREE.ACESFilmicToneMapping;
          const pmrem = new THREE.PMREMGenerator(gl);
          scene.environment = pmrem.fromScene(new RoomEnvironment(), 0.04).texture;
        }}
      >
        <ambientLight intensity={0.5} />
        <directionalLight position={[5, 8, 4]} intensity={1.6} />
        <Suspense fallback={null}>
          <HeroMesh />
        </Suspense>
        <OrbitControls enableZoom={false} enablePan={false} enableDamping dampingFactor={0.06} />
      </Canvas>
      {progress < 100 && (
        <div className="absolute inset-0 flex flex-col items-center justify-center gap-3 bg-charcoal-surface/80">
          <div className="w-40 h-1 rounded bg-white/10 overflow-hidden">
            <div className="h-full accent-gradient transition-all duration-200" style={{ width: `${progress}%` }} />
          </div>
          <div className="text-xs text-slate-500 truncate max-w-[80%]">{item}</div>
        </div>
      )}
      <div className="absolute bottom-3 left-3 px-2.5 py-1 rounded-md bg-black/40 border border-white/10 text-[11px] text-slate-400 backdrop-blur-sm">
        {t("真实重建资产 · 拖拽旋转")}
      </div>
    </div>
  );
}

/* ---------- helpers ---------- */

function fmt(n?: number): string {
  return n === undefined ? "—" : Math.round(n).toLocaleString();
}

const STACK = [
  "COLMAP", "OpenMVS", "three.js", "React", "R3F", "FastAPI",
  "CUDA", "Python", "SQLite", "Vite", "TypeScript", "Tailwind",
];

const HOW: { no: string; tag: string; title: string; body: string }[] = [
  { no: "01", tag: "采集", title: "环绕实拍", body: "同一主体 20~150 张不同视角的照片。重叠 70% 以上,主体静止,光照均匀。手机就够。" },
  { no: "02", tag: "上传", title: "拖进网页", body: "拖拽或选择照片批量上传,自动质检过滤模糊与重复帧,任务即时入队。" },
  { no: "03", tag: "重建", title: "GPU 全自动管线", body: "V100 上 COLMAP 配准 → OpenMVS 稠密 → 网格 → 16K 纹理,九个阶段进度实时可见。" },
  { no: "04", tag: "交付", title: "工作台编排导出", body: "3D 工作台查看、变换、素模/线框检查,组合场景一键导出 GLB,直进 UE / Blender。" },
];

const PLATFORMS = [
  { name: "Web", sub: "three.js · WebGL", items: ["嵌入查看器 iframe", "React 项目集成", "只读分享链接"] },
  { name: "Unreal Engine", sub: "glTF 2.0 导入", items: ["静态网格 + 材质", "几何报告随附", "候选级交付标记"] },
  { name: "Blender / DCC", sub: "glTF 全兼容", items: ["二次修整与重拓扑", "减面 / LOD 制作", "烘焙与再导出"] },
];

export default function Home() {
  const { t } = useI18n();
  const [jobs, setJobs] = useState<Job[]>([]);
  const [error, setError] = useState<string | null>(null);

  useEffect(() => {
    window.scrollTo(0, 0);
    api.jobs().then(setJobs).catch((e) => setError(e.message));
  }, []);

  const completed = jobs.filter((j) => j.status === "completed");
  const results = completed.map((j) => ({ job: j, res: parseResult(j) })).filter((x) => x.res);
  const totalFaces = results.reduce((acc, x) => acc + (x.res?.geometryReport?.triangles ?? 0), 0);
  const maxFaces = results.reduce((acc, x) => Math.max(acc, x.res?.geometryReport?.triangles ?? 0), 0);
  const fullUv = results.filter(
    (x) =>
      x.res?.geometryReport?.uvTriangles &&
      x.res.geometryReport.triangles &&
      x.res.geometryReport.uvTriangles >= x.res.geometryReport.triangles,
  ).length;
  const totalInputs = results.reduce((acc, x) => acc + (x.res?.inputImages ?? 0), 0);

  const showcase = results
    .sort((a, b) => (b.res?.geometryReport?.triangles ?? 0) - (a.res?.geometryReport?.triangles ?? 0))
    .slice(0, 3);

  return (
    <div className="min-h-screen bg-charcoal text-slate-200">
      <Nav />

      {/* ===== hero ===== */}
      <section className="relative pt-36 pb-24 overflow-hidden">
        <div className="absolute inset-0 grid-bg pointer-events-none" />
        <div
          className="absolute inset-0 pointer-events-none"
          style={{
            background:
              "radial-gradient(55% 45% at 78% 18%, rgba(108,140,255,.15), transparent 62%), radial-gradient(40% 35% at 12% 28%, rgba(176,108,255,.10), transparent 60%)",
          }}
        />
        <div className="relative max-w-6xl mx-auto px-6 grid lg:grid-cols-2 gap-14 items-center">
          <div>
            <p className="eyebrow animate-fadeUp">PHOTOGRAMMETRY · GPU PIPELINE · UE-READY</p>
            <h1 className="text-[56px] md:text-[72px] font-black leading-[1.04] tracking-tight animate-fadeUp">
              <span className="hero-gradient-text">{t("照片进来")}</span>
              <br />
              <span className="hero-gradient-text">{t("3D 资产出去")}</span>
            </h1>
            <p className="mt-7 text-lg text-slate-400 max-w-xl leading-relaxed animate-fadeUp">
              {t("环绕实拍一组照片,GPU 管线自动完成配准、稠密重建、网格与纹理,")}
              {t("交付")} <b className="text-slate-200">100% UV</b> {t("的 GLB——直接进 UE、three.js 或 Blender。")}
            </p>
            <p className="mt-3 text-sm text-slate-500 max-w-xl leading-relaxed animate-fadeUp">
              {t("也可在工作台通过文字提示创建和编辑风格化 3D 场景。")}
            </p>
            <div className="mt-10 flex flex-wrap gap-3 animate-fadeUp">
              <Link
                to="/studio"
                className="px-7 py-3.5 rounded-xl accent-gradient text-white font-semibold hover:brightness-110 hover:scale-[1.02] transition shadow-glow-cyan inline-flex items-center gap-2"
              >
                {t("上传照片开始重建")} <ArrowRight size={16} />
              </Link>
              <Link
                to="/generate"
                className="px-7 py-3.5 rounded-xl border border-white/15 text-slate-300 hover:bg-white/5 hover:border-white/25 transition inline-flex items-center gap-2"
              >
                {t("用提示词生成 3D")}
              </Link>
              <a
                href="#how"
                className="px-5 py-3.5 rounded-xl text-slate-400 hover:text-slate-200 transition inline-flex items-center gap-1.5"
              >
                {t("工作原理")} <ArrowRight size={14} />
              </a>
            </div>
          </div>
          <Reveal delay={120}>
            <HeroCanvas />
          </Reveal>
        </div>
      </section>

      {/* ===== stack wall ===== */}
      <section className="border-y border-white/5 py-10 bg-charcoal-surface/40">
        <div className="max-w-6xl mx-auto px-6">
          <Reveal>
            <p className="text-center text-xs text-slate-600 mb-6 tracking-[.2em]">
              {t("驱动本项目的开源技术与硬件")}
            </p>
            <div className="flex flex-wrap justify-center gap-3">
              {STACK.map((s) => (
                <span
                  key={s}
                  className="font-mono text-[13px] font-semibold text-slate-500 border border-white/10 rounded-full px-4 py-1.5 hover:text-accent hover:border-accent/50 transition-colors cursor-default"
                >
                  {s}
                </span>
              ))}
            </div>
          </Reveal>
        </div>
      </section>

      {/* ===== how: 01-04 ===== */}
      <section id="how" className="max-w-6xl mx-auto px-6 py-32">
        <Reveal>
          <p className="eyebrow">{t("工作原理")}</p>
          <h2 className="h-display mb-4">
            {t("从照片到上线,")}<span className="hero-gradient-text">{t("全程四个阶段")}</span>
          </h2>
          <p className="h-sub">{t("每一步的输入输出都落盘可查——上传的那一刻起,进度就在页面上流。")}</p>
        </Reveal>
        <div className="grid md:grid-cols-2 gap-5 mt-12">
          {HOW.map((h, i) => (
            <Reveal key={h.no} delay={i * 90}>
              <div className="glass card-lift rounded-2xl p-8 relative overflow-hidden h-full">
                <div className="absolute -top-3 right-5 font-mono text-[96px] font-black text-white/[.04] group-hover:text-accent/10 select-none leading-none">
                  {h.no}
                </div>
                <span className="inline-flex items-center text-[11px] px-3 py-1 rounded-full bg-accent/12 text-accent font-mono mb-5">
                  {h.no} · {t(h.tag)}
                </span>
                <h3 className="text-xl font-bold mb-3">{t(h.title)}</h3>
                <p className="text-slate-400 text-sm leading-relaxed">{t(h.body)}</p>
              </div>
            </Reveal>
          ))}
        </div>
      </section>

      {/* ===== showcase ===== */}
      <section className="max-w-6xl mx-auto px-6 py-28">
        <Reveal>
          <p className="eyebrow">{t("用 Scoil3 打造")}</p>
          <h2 className="h-display mb-4">
            {t("交付清单里")}<span className="hero-gradient-text">{t("全是真家伙")}</span>
          </h2>
          <p className="h-sub">
            {t("每一件都是管线真实跑出来的资产:面数、UV 覆盖、耗时全部来自几何报告,不做概念图。")}
          </p>
        </Reveal>
        {error && <p className="text-sm text-red-400/80 mb-6">后端不可达: {error}</p>}
        <div className="grid md:grid-cols-3 gap-5 mt-12">
          {showcase.map(({ job, res }, i) => {
            const g = res?.geometryReport;
            const isGerrard = job.id.startsWith("b7b025d90d");
            const name = t(isGerrard ? "Gerrard Hall 大厅" : "村落航拍场景");
            return (
              <Reveal key={job.id} delay={i * 100}>
                <div className="glass card-lift rounded-2xl overflow-hidden h-full">
                  <div
                    className="h-40 relative"
                    style={{
                      background:
                        "radial-gradient(60% 80% at 50% 35%, rgba(108,140,255,.22), transparent 72%), linear-gradient(160deg,#10141d,#151b28)",
                    }}
                  >
                    <div
                      className="absolute inset-0 opacity-40"
                      style={{
                        backgroundImage:
                          "linear-gradient(rgba(255,255,255,.05) 1px, transparent 1px), linear-gradient(90deg, rgba(255,255,255,.05) 1px, transparent 1px)",
                        backgroundSize: "22px 22px",
                      }}
                    />
                    <div className="absolute inset-0 flex items-center justify-center">
                      {isGerrard ? (
                        <Cpu className="text-slate-700 group-hover:text-accent/70 transition-colors" size={44} />
                      ) : (
                        <Camera className="text-slate-700 group-hover:text-accent/70 transition-colors" size={44} />
                      )}
                    </div>
                    <span className="absolute top-3 right-3 text-[10.5px] px-2 py-0.5 rounded-full bg-emerald-400/10 text-emerald-300">
                      {res?.qualityTier ?? "mvs-candidate"}
                    </span>
                  </div>
                  <div className="p-5">
                    <div className="font-bold text-sm mb-1">{name}</div>
                    <div className="font-mono text-[11px] text-slate-500">{job.id.slice(0, 16)}</div>
                    <div className="grid grid-cols-2 gap-x-3 gap-y-1 mt-4 text-xs">
                      <span className="text-slate-500">
                        {t("面")}{" "}
                        <span className="text-slate-300 font-mono">
                          {g?.triangles ? (g.triangles / 1e6).toFixed(2) + "M" : "—"}
                        </span>
                      </span>
                      <span className="text-slate-500">
                        UV{" "}
                        <span className="text-emerald-300 font-mono">
                          {g?.uvTriangles && g.triangles
                            ? Math.round((g.uvTriangles / g.triangles) * 100) + "%"
                            : "—"}
                        </span>
                      </span>
                      <span className="text-slate-500">
                        {t("输入")} <span className="text-slate-300 font-mono">{res?.inputImages ?? "—"} {t("图")}</span>
                      </span>
                      <span className="text-slate-500">
                        {t("耗时")} <span className="text-slate-300 font-mono">{res?.elapsedSeconds ?? "—"}s</span>
                      </span>
                    </div>
                  </div>
                </div>
              </Reveal>
            );
          })}
        </div>
      </section>

      {/* ===== stats ===== */}
      <section className="max-w-6xl mx-auto px-6 pb-28">
        <Reveal>
          <div className="grid grid-cols-2 md:grid-cols-5 gap-4">
            {[
              { label: "已完成任务", value: fmt(completed.length) },
              { label: "输入照片合计", value: fmt(totalInputs) },
              { label: "交付三角面合计", value: fmt(totalFaces) },
              { label: "最大单件面数", value: fmt(maxFaces) },
              { label: "100% UV 覆盖", value: `${fullUv}/${results.length || 0}` },
            ].map((s) => (
              <div key={s.label} className="glass card-lift rounded-2xl p-6">
                <div className="text-[26px] font-bold font-mono">{s.value}</div>
                <div className="text-slate-500 text-sm mt-1.5">{t(s.label)}</div>
              </div>
            ))}
          </div>
        </Reveal>
      </section>

      {/* ===== pipeline capability ===== */}
      <section id="pipeline" className="max-w-6xl mx-auto px-6 py-28">
        <Reveal>
          <p className="eyebrow">{t("重建管线")}</p>
          <h2 className="h-display mb-4">
            {t("3D 重建所需的")}<span className="hero-gradient-text">{t("每一环")}</span>
          </h2>
          <p className="h-sub">{t("六环全部在 CUDA 上执行,每环的阈值与开关都暴露为可调参数。")}</p>
        </Reveal>
        <div className="grid md:grid-cols-2 lg:grid-cols-3 gap-5 mt-12">
          {[
            { icon: ScanLine, t: "配准与建图", b: "COLMAP SIFT + 束调整,100/100 全配准实测,阈值全可调" },
            { icon: Cloud, t: "稠密深度", b: "OpenMVS 深度图融合,分辨率上限可推到 3072" },
            { icon: Boxes, t: "网格双路径", b: "标准 Delaunay 图割(连通优先)/ 自研 GPU Surface Nets(23 秒全程)" },
            { icon: PackageCheck, t: "纹理烘焙", b: "16K 图集 + 接缝处理,垃圾位姿视图自动剔除" },
            { icon: Cpu, t: "全 GPU 执行", b: "特征/匹配/束调整/深度/网格/纹理全程 CUDA" },
            { icon: Container, t: "自托管", b: "整套系统运行在你自己的机器上,数据不出内网" },
          ].map((p, i) => (
            <Reveal key={t(p.t)} delay={i * 70}>
              <div className="glass card-lift rounded-2xl p-6 h-full group">
                <p.icon className="text-accent mb-4 group-hover:scale-110 transition-transform" size={22} />
                <div className="font-semibold mb-2 text-sm">{t(p.t)}</div>
                <div className="text-slate-400 text-xs leading-relaxed">{t(p.b)}</div>
              </div>
            </Reveal>
          ))}
        </div>
        <Reveal>
          <div className="glass rounded-xl p-6 mt-8 flex flex-wrap gap-x-8 gap-y-2 text-sm text-slate-400 items-center">
            <span className="font-semibold text-slate-300 inline-flex items-center gap-2">
              <CheckCircle2 size={15} className="text-accent" /> {t("质量原则")}
            </span>
            <span>{t("· 多视图才进管线")}</span>
            <span>{t("· 执行完成 ≠ 质量通过")}</span>
            <span>{t("· 尺度未实测即如实标注")}</span>
            <Link to="/features" className="text-accent inline-flex items-center gap-1 hover:underline ml-auto">
              {t("全部能力")} <ArrowRight size={14} />
            </Link>
          </div>
        </Reveal>
      </section>

      {/* ===== verified quotes ===== */}
      <section className="max-w-6xl mx-auto px-6 py-28">
        <Reveal>
          <p className="eyebrow">{t("验证记录")}</p>
          <h2 className="h-display mb-4">
            {t("不说概念话,")}<span className="hero-gradient-text">{t("只报实测数")}</span>
          </h2>
        </Reveal>
        <div className="grid md:grid-cols-3 gap-5 mt-12">
          {[
            {
              big: "100 / 100",
              body: "21MP 高清数据集全部配准。14.28M 稠密点、296 万面网格、几何报告 issues 为空。",
              src: "gerrard-hall @ 3072 深度",
            },
            {
              big: "23 秒",
              body: "纯 GPU 路径从稠密点到纹理 GLB 的全程耗时(47 图场景)。纹理阶段 16 秒。",
              src: "remote-real @ Surface Nets 512",
            },
            {
              big: "234 → 18",
              body: "碎片组件数从 Surface Nets 路径切换到标准重建路径并封小孔后的对比。单一连通体交付。",
              src: "A/B 对照实验",
            },
          ].map((v, i) => (
            <Reveal key={v.big} delay={i * 100}>
              <div className="glass card-lift rounded-2xl p-8 h-full">
                <div className="text-[34px] font-black font-mono hero-gradient-text mb-4">{t(v.big)}</div>
                <p className="text-slate-400 text-sm leading-relaxed">{t(v.body)}</p>
                <p className="text-slate-600 text-xs mt-4 font-mono">{t(v.src)}</p>
              </div>
            </Reveal>
          ))}
        </div>
      </section>

      {/* ===== platforms ===== */}
      <section className="max-w-6xl mx-auto px-6 py-28">
        <Reveal>
          <p className="eyebrow">{t("发布")}</p>
          <h2 className="h-display mb-12">
            {t("一个 GLB,")}<span className="hero-gradient-text">{t("三个去处")}</span>
          </h2>
        </Reveal>
        <div className="grid md:grid-cols-3 gap-5">
          {PLATFORMS.map((p, i) => (
            <Reveal key={t(p.name)} delay={i * 90}>
              <div className="glass card-lift rounded-2xl p-8 h-full">
                <div className="font-bold text-lg mb-1">{t(p.name)}</div>
                <div className="text-accent font-mono text-xs mb-5">{t(p.sub)}</div>
                <ul className="space-y-2.5 text-sm text-slate-400">
                  {p.items.map((i) => (
                    <li key={i} className="flex items-center gap-2">
                      <CheckCircle2 size={14} className="text-emerald-400 shrink-0" />
                      {t(i)}
                    </li>
                  ))}
                </ul>
              </div>
            </Reveal>
          ))}
        </div>
      </section>

      {/* ===== final CTA ===== */}
      <section className="max-w-6xl mx-auto px-6 pb-32">
        <Reveal>
          <div
            className="rounded-3xl p-14 text-center relative overflow-hidden"
            style={{
              background: "linear-gradient(135deg, rgba(108,140,255,.13), rgba(176,108,255,.10))",
              border: "1px solid rgba(255,255,255,.09)",
            }}
          >
            <div className="absolute inset-0 grid-bg opacity-60 pointer-events-none" />
            <div className="relative">
              <h2 className="text-4xl md:text-5xl font-black tracking-tight mb-4">
                {t("开始用")} <span className="hero-gradient-text">{t("真实照片")}</span> {t("造 3D")}
              </h2>
              <p className="text-slate-400 mb-10 max-w-lg mx-auto">
                {t("打开工作台,上传环绕实拍,看 GPU 管线一步一步把照片变成可交付的资产。")}
              </p>
              <Link
                to="/studio"
                className="px-9 py-4 rounded-xl accent-gradient text-white font-semibold hover:brightness-110 hover:scale-[1.02] transition shadow-glow-cyan inline-flex items-center gap-2"
              >
                {t("进入工作台")} <ArrowRight size={16} />
              </Link>
            </div>
          </div>
        </Reveal>
      </section>

      <Footer />
    </div>
  );
}
