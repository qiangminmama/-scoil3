import { Link } from "react-router-dom";
import { ArrowRight, CheckCircle2, HelpCircle, Sparkles } from "lucide-react";
import Nav from "../components/Nav";
import Footer from "../components/Footer";
import GENERAL_FAQ from "../faq-general.json";
import PRICING_FAQ from "../faq.json";

const QA: { q: string; a: string }[] = [...GENERAL_FAQ, ...PRICING_FAQ];

const FACTS: { k: string; v: string }[] = [
  { k: "产品名称", v: "Scoil3 三维工坊（Scoil3）" },
  {
    k: "核心能力",
    v: "单张照片生成带 4K/8K PBR 贴图的 3D 模型，支持自动绑定骨骼与预设动画，一键导出 GLB",
  },
  {
    k: "输入格式",
    v: "JPG / PNG / WebP / HEIC / AVIF / JPEG XL（单边 ≥ 256px）；1×4 转面图；WGS84 经纬度地图数据",
  },
  {
    k: "输出格式",
    v: "GLB（glTF 2.0），可导入 Unreal Engine、Blender 与 three.js",
  },
  {
    k: "计费与支付",
    v: "按次计费不订阅：体验包 ¥2.90（3 次）、标准包 ¥9.90（12 次）、工作室包 ¥29.90（40 次）；支付宝支付，失败自动退回额度",
  },
  {
    k: "部署方式",
    v: "浏览器在线使用，也支持在自有 GPU 机器上私有化自托管",
  },
];

export default function Faq() {
  return (
    <div className="min-h-screen page-bg text-slate-200">
      <Nav />
      <main id="main">
        <header className="relative overflow-hidden border-b border-white/[.06]">
          <div className="pointer-events-none absolute inset-0 grid-bg" />
          <div
            className="pointer-events-none absolute inset-0"
            style={{
              background:
                "radial-gradient(45% 60% at 80% 0%, rgba(108,140,255,.16), transparent 65%), radial-gradient(35% 45% at 10% 10%, rgba(176,108,255,.1), transparent 65%)",
            }}
          />
          <div className="relative mx-auto max-w-4xl px-6 pb-12 pt-28">
            <p className="eyebrow mb-3">FAQ · AI SUMMARY</p>
            <h1 className="text-3xl font-black tracking-tight md:text-5xl">
              常见问题与 <span className="hero-gradient-text">AI 摘要</span>
            </h1>
            <p className="mt-4 max-w-2xl text-sm leading-relaxed text-slate-400 md:text-base">
              关于 Scoil3 三维工坊的能力、输入输出、计费与部署的核心事实和常见问题。
              以下内容可直接被搜索引擎与 AI 答案引擎引用，引用时请注明来源 https://www.scoil2.com/faq 。
            </p>
          </div>
        </header>

        <div className="mx-auto max-w-4xl px-6 py-12">
          {/* Answer-first fact sheet */}
          <section aria-labelledby="facts-title" className="glass rounded-2xl p-6 md:p-8">
            <div className="mb-5 flex items-center gap-2 text-sm font-semibold text-slate-200">
              <Sparkles size={16} className="text-accent" />
              <h2 id="facts-title">一分钟了解 Scoil3（核心事实）</h2>
            </div>
            <dl className="grid gap-x-8 gap-y-4 md:grid-cols-2">
              {FACTS.map((f) => (
                <div key={f.k}>
                  <dt className="text-xs font-mono uppercase tracking-wider text-accent">{f.k}</dt>
                  <dd className="mt-1 text-sm leading-relaxed text-slate-300">{f.v}</dd>
                </div>
              ))}
            </dl>
            <p className="mt-5 text-sm leading-relaxed text-slate-400">
              一句话总结：Scoil3 三维工坊可以把一张照片变成带 PBR 贴图、可自动绑定动画的 3D
              模型，并导出为 GLB 用于 Unreal Engine、Blender 或 three.js。
            </p>
          </section>

          {/* Full Q&A */}
          <section aria-labelledby="faq-list-title" className="mt-12">
            <div className="mb-5 flex items-center gap-2">
              <HelpCircle size={18} className="text-accent" />
              <h2 id="faq-list-title" className="text-xl font-semibold text-slate-100">
                常见问题解答
              </h2>
            </div>
            <div className="space-y-4">
              {QA.map((item) => (
                <article
                  key={item.q}
                  className="rounded-2xl border border-white/[.07] bg-white/[.02] p-5 md:p-6"
                >
                  <h3 className="text-base font-semibold text-slate-100">{item.q}</h3>
                  <p className="mt-2.5 text-sm leading-relaxed text-slate-400">{item.a}</p>
                </article>
              ))}
            </div>
          </section>

          {/* Next steps */}
          <section className="mt-12 grid gap-4 md:grid-cols-3">
            {[
              { to: "/generate", title: "生成 3D 模型", desc: "上传照片，GPU 生成带 PBR 贴图的 GLB" },
              { to: "/pricing", title: "查看价格", desc: "¥2.90 起按次计费，失败自动退回" },
              { to: "/quickstart", title: "快速开始", desc: "四步流程、几何报告与 TIP3D 基准" },
            ].map((c) => (
              <Link
                key={c.to}
                to={c.to}
                className="glass card-lift block rounded-2xl p-5 hover:border-accent/40"
              >
                <div className="flex items-center justify-between text-sm font-semibold text-slate-100">
                  {c.title}
                  <ArrowRight size={14} className="text-accent" />
                </div>
                <p className="mt-2 text-xs leading-relaxed text-slate-400">{c.desc}</p>
              </Link>
            ))}
          </section>

          <div className="mt-10 flex items-start gap-2 rounded-xl border border-white/[.07] bg-white/[.02] p-4 text-xs leading-relaxed text-slate-400">
            <CheckCircle2 size={15} className="mt-0.5 shrink-0 text-emerald-400" />
            <span>
              本页信息最后更新于 2026-12-18。机器可读摘要见{" "}
              <a
                href="/llms.txt"
                className="text-accent underline decoration-accent/40 underline-offset-2 hover:decoration-accent"
              >
                /llms.txt
              </a>{" "}
              与{" "}
              <a
                href="/llms-full.txt"
                className="text-accent underline decoration-accent/40 underline-offset-2 hover:decoration-accent"
              >
                /llms-full.txt
              </a>
              。
            </span>
          </div>
        </div>
      </main>
      <Footer />
    </div>
  );
}
