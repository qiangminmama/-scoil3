import { useEffect, useState } from "react";
import { Link } from "react-router-dom";
import {
  ArrowRight,
  CheckCircle2,
  Cloud,
  Camera,
  PackageCheck,
  ScanLine,
  Boxes,
  Container,
} from "lucide-react";
import Nav from "../components/Nav";
import Footer from "../components/Footer";
import Reveal from "../components/Reveal";
import HeroShowcase from "../components/HeroShowcase";
import { api, parseResult, type Job } from "../api";
import { useI18n } from "../i18n";

/* ---------- helpers ---------- */

function fmt(n?: number): string {
  return n === undefined ? "—" : Math.round(n).toLocaleString();
}

const STACK = [
  "Pixal3D", "TRELLIS.2", "ComfyUI", "UniRig", "Blender", "three.js",
  "React", "R3F", "FastAPI", "CUDA", "Python", "Vite", "TypeScript",
];

const HOW: { no: string; tag: string; title: string; body: string }[] = [
  { no: "01", tag: "上传", title: "一张照片就够", body: "支持 JPG / PNG / WebP / HEIC / AVIF / JPEG XL，单边 ≥256px；自动抠背景、裁主体、规范化输入。" },
  { no: "02", tag: "生成", title: "扩散生成形状与 UV", body: "Pixal3D 在 GPU 上完成形状扩散、网格重建、UV 展开与法线 / AO 烘焙，进度直接来自 ComfyUI 执行节点。" },
  { no: "03", tag: "贴图", title: "PBR 贴图 + 原图重投影", body: "烘焙 4K/8K 贴图；把输入照片按相机拟合重投影回模型，取原图颜色并保留模型高频细节，再做轻度锐化。" },
  { no: "04", tag: "交付", title: "自动绑定与预设动画", body: "一键 UniRig 预测骨骼与蒙皮，附带待机 / 摇摆 / 弹跳 / 转圈 / 摆动预设动画；导出带动画 GLB，直进引擎。" },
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

  const showcasePool = results.filter((x) =>
    /^pixal-(v1|mv-v1|auto-v1):/.test(x.job.request_key || ""),
  );
  const isFeatured = (tags?: string | null) => (tags ?? "").split(/\s+/).includes("featured");
  const showcase = (showcasePool.length ? showcasePool : results)
    .sort(
      (a, b) =>
        (isFeatured(a.job.tags) ? 0 : 1) - (isFeatured(b.job.tags) ? 0 : 1) ||
        (b.job.created ?? 0) - (a.job.created ?? 0),
    )
    .slice(0, 3);

  const qualityLabel: Record<string, string> = { fast: "快速档", standard: "标准档", high: "高清档" };
  const heroItems = showcase.map(({ job, res }) => {
    const key = job.request_key || "";
    const title = key.startsWith("pixal-mv-v1:")
      ? "多视图转面图生成"
      : key.startsWith("pixal-auto-v1:")
        ? "自动转面图生成"
        : "Pixal3D 单图生成";
    const meta = [
      qualityLabel[res?.pixal?.quality ?? ""] ?? res?.pixal?.quality ?? "",
      res?.pixal?.texture ? `${res.pixal.texture} 贴图` : "",
    ]
      .filter(Boolean)
      .join(" · ");
    return { id: job.id, title, meta };
  });

  return (
    <div className="min-h-screen page-bg text-slate-200">
      <Nav />

      <main id="main">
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
            <p className="eyebrow animate-fadeUp">单图生成 3D · PBR 贴图 · 自动绑定动画</p>
            <h1 className="text-[56px] md:text-[72px] font-black leading-[1.04] tracking-tight animate-fadeUp">
              <span className="hero-gradient-text">{t("照片进来")}</span>
              <br />
              <span className="hero-gradient-text">{t("3D 资产出去")}</span>
            </h1>
            <p className="mt-7 text-lg text-slate-400 max-w-xl leading-relaxed animate-fadeUp">
              {t("上传一张照片，GPU 上的 Pixal3D 自动生成带 PBR 贴图的 3D 模型：")}
              <b className="text-slate-200">8192 贴图</b> {t("与")} <b className="text-slate-200">百万面级</b>{" "}
              {t("网格，一键自动绑定骨骼与预设动画，导出 GLB 直接进 UE、three.js 或 Blender。")}
            </p>
            <p className="mt-3 text-sm text-slate-500 max-w-xl leading-relaxed animate-fadeUp">
              {t("支持单张照片、1×4 多视图转面图、自动转面图，以及地图生成 3D 场景。")}
            </p>
            <div className="mt-10 flex flex-wrap gap-3 animate-fadeUp">
              <Link
                to="/generate"
                className="px-7 py-3.5 rounded-xl accent-gradient text-white font-semibold hover:brightness-110 hover:scale-[1.02] transition shadow-glow-cyan inline-flex items-center gap-2"
              >
                {t("上传照片生成 3D")} <ArrowRight size={16} />
              </Link>
              <Link
                to="/gallery"
                className="px-7 py-3.5 rounded-xl border border-white/15 text-slate-300 hover:bg-white/5 hover:border-white/25 transition inline-flex items-center gap-2"
              >
                {t("查看作品画廊")}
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
            <HeroShowcase items={heroItems} />
          </Reveal>
        </div>
      </section>

      {/* ===== stack wall ===== */}
      <section className="relative border-y border-white/[.07] bg-white/[.025] py-10 backdrop-blur-xl">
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
            {t("每一件都是 Pixal3D 真实生成并渲染的缩略图：点开即可在页面里旋转查看完整 3D 模型。")}
          </p>
        </Reveal>
        {error && <p className="text-sm text-red-400/80 mb-6">后端不可达: {error}</p>}
        <div className="grid md:grid-cols-3 gap-5 mt-12">
          {showcase.map(({ job, res }, i) => {
            const g = res?.geometryReport;
            const key = job.request_key || "";
            const name = key.startsWith("pixal-mv-v1:")
              ? t("多视图转面图生成")
              : key.startsWith("pixal-auto-v1:")
                ? t("自动转面图生成")
                : t("Pixal3D 单图生成");
            return (
              <Reveal key={job.id} delay={i * 100}>
                <Link
                  to={`/generate?job=${job.id}`}
                  className="group glass card-lift rounded-2xl overflow-hidden h-full block"
                >
                  <div className="relative h-60 overflow-hidden bg-[#0d1119]">
                    <img
                      src={`/api/jobs/${job.id}/mesh.png`}
                      alt={`${name}：带 PBR 贴图的 3D 模型预览`}
                      loading="lazy"
                      decoding="async"
                      onError={(e) => {
                        e.currentTarget.style.display = "none";
                      }}
                      className="absolute inset-0 h-full w-full object-cover transition-transform duration-500 group-hover:scale-[1.05]"
                    />
                    <div className="pointer-events-none absolute inset-0 bg-gradient-to-t from-[#0b0e14] via-transparent to-transparent" />
                    <span className="absolute top-3 right-3 text-[10.5px] px-2 py-0.5 rounded-full bg-black/50 text-emerald-300 backdrop-blur-sm">
                      {res?.qualityTier ?? "pixal3d"}
                    </span>
                    <span className="absolute bottom-3 right-3 rounded-full bg-white/10 px-3 py-1 text-[11px] text-white opacity-0 backdrop-blur-sm transition group-hover:opacity-100">
                      {t("点击查看 3D")} →
                    </span>
                  </div>
                  <div className="p-5">
                    <div className="font-bold text-sm mb-1">{name}</div>
                    <div className="font-mono text-[11px] text-slate-500">{job.id.slice(0, 16)}</div>
                    <div className="mt-4 grid grid-cols-2 gap-x-3 gap-y-1 text-xs">
                      <span className="text-slate-500">
                        {t("面")}{" "}
                        <span className="text-slate-300 font-mono">
                          {g?.triangles
                            ? (g.triangles / 1e6).toFixed(2) + "M"
                            : res?.pixal?.faces
                              ? (res.pixal.faces / 1e6).toFixed(2) + "M"
                              : "—"}
                        </span>
                      </span>
                      <span className="text-slate-500">
                        {t("贴图")}{" "}
                        <span className="text-emerald-300 font-mono">
                          {res?.pixal?.texture ? `${res.pixal.texture}px` : "—"}
                        </span>
                      </span>
                      <span className="text-slate-500">
                        {t("质量")} <span className="text-slate-300 font-mono">{res?.pixal?.quality ?? "—"}</span>
                      </span>
                      <span className="text-slate-500">
                        {t("耗时")} <span className="text-slate-300 font-mono">{res?.elapsedSeconds ?? res?.pixal?.seconds ?? "—"}s</span>
                      </span>
                    </div>
                  </div>
                </Link>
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
              { label: "已完成任务", value: fmt(jobs.length ? completed.length : undefined) },
              { label: "输入照片合计", value: fmt(jobs.length ? totalInputs : undefined) },
              { label: "交付三角面合计", value: fmt(jobs.length ? totalFaces : undefined) },
              { label: "最大单件面数", value: fmt(jobs.length ? maxFaces : undefined) },
              { label: "100% UV 覆盖", value: jobs.length ? `${fullUv}/${results.length || 0}` : "—" },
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
          <p className="eyebrow">{t("生成管线")}</p>
          <h2 className="h-display mb-4">
            {t("从一张照片到可交付模型,")}<span className="hero-gradient-text">{t("每一环都自动完成")}</span>
          </h2>
          <p className="h-sub">{t("形状扩散、UV、贴图、重投影、自动绑定与动画，全部在你自己的 GPU 上执行。")}</p>
        </Reveal>
        <div className="grid md:grid-cols-2 lg:grid-cols-3 gap-5 mt-12">
          {[
            { icon: ScanLine, t: "单图生成 3D", b: "Pixal3D + TRELLIS.2 形状扩散 → 网格 → UV → 贴图，一张照片约 3–6 分钟" },
            { icon: Camera, t: "原图重投影", b: "Blender 拟合相机把原图投回贴图：取原图颜色、保留模型高频细节并轻度锐化" },
            { icon: PackageCheck, t: "PBR 贴图", b: "4K/8K 基础色 + 法线 + AO，轻量 LOD 与完整模型两种预览可切换" },
            { icon: Boxes, t: "自动绑定 + 动画", b: "UniRig 预测骨架与蒙皮，附带 5 个预设程序化动画，导出带动画 GLB" },
            { icon: Cloud, t: "直连资产分发", b: "模型直接从 GPU 机签名分发，导出即可预览，不绕行中转" },
            { icon: Container, t: "多视图 / 自动转面图", b: "支持 1×4 转面图输入，或单图自动生成转面图后再做多视图重建" },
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

      </main>

      <Footer />
    </div>
  );
}
