import { Link } from "react-router-dom";
import { ArrowRight, Boxes, Clock3, Globe2, Share2, Sparkles } from "lucide-react";
import Nav from "../components/Nav";
import Footer from "../components/Footer";

const SOON = [
  {
    icon: Globe2,
    title: "在线浏览 3DGS",
    body: "重建结果直接在浏览器里漫游：网格与 3D 高斯泼溅场景共用一套视角控制。",
  },
  {
    icon: Share2,
    title: "分享与协作",
    body: "一条只读链接发给客户或同事，评论、标注与版本对比都在同一个世界里完成。",
  },
  {
    icon: Boxes,
    title: "世界编排",
    body: "把多个单体资产拼成可漫游的场景，摆位、材质与环境一次导出。",
  },
];

/** Placeholder shown while the 3D Worlds section is not open yet. */
export default function WorldsSoon() {
  return (
    <div className="min-h-screen page-bg text-slate-200">
      <Nav />
      <main className="relative overflow-hidden pt-14">
        <div className="pointer-events-none absolute inset-0 grid-bg" />
        <div
          className="pointer-events-none absolute inset-0"
          style={{
            background:
              "radial-gradient(45% 55% at 25% 15%, rgba(108,140,255,.16), transparent 65%), radial-gradient(35% 45% at 85% 85%, rgba(176,108,255,.12), transparent 65%)",
          }}
        />

        <section className="relative mx-auto flex min-h-[calc(100vh-3.5rem)] max-w-4xl flex-col items-center justify-center px-5 py-20 text-center md:px-6">
          <span className="inline-flex items-center gap-2 rounded-full border border-amber-300/25 bg-amber-300/[.07] px-3 py-1 text-xs text-amber-200 backdrop-blur-md">
            <Clock3 size={13} /> 待开放
          </span>

          <div className="glass-strong mt-8 w-full px-6 py-10 md:px-12 md:py-12">
            <h1 className="text-4xl font-black tracking-tight md:text-5xl">
              3D 世界 <span className="hero-gradient-text">即将开放</span>
            </h1>
            <p className="mx-auto mt-5 max-w-xl text-sm leading-relaxed text-slate-400 md:text-base">
              这个板块正在打磨中：在线浏览重建生成的 3D 网格与 3DGS 场景、分享与协作能力会在后续开放。
              现在可以先上传照片生成带贴图的 3D 模型，或从地图生成 3D 场景。
            </p>

            <div className="mt-9 grid gap-3 text-left md:grid-cols-3">
              {SOON.map((item) => (
                <div
                  key={item.title}
                  className="panel card-lift p-5"
                >
                  <span className="grid h-8 w-8 place-items-center rounded-lg border border-white/10 bg-white/[.05] text-accent">
                    <item.icon size={15} />
                  </span>
                  <div className="mt-3 text-sm font-semibold text-slate-200">{item.title}</div>
                  <p className="mt-1.5 text-[12px] leading-relaxed text-slate-500">{item.body}</p>
                </div>
              ))}
            </div>

            <div className="mt-9 flex flex-wrap items-center justify-center gap-3">
              <Link to="/generate" className="btn-primary">
                <Sparkles size={15} /> 去生成 3D 模型 <ArrowRight size={14} />
              </Link>
              <Link to="/map-3d" className="btn-ghost">
                <Boxes size={15} /> 地图建模
              </Link>
            </div>
          </div>

          <p className="mt-8 text-[11px] text-slate-500">
            已生成的任务仍可在{" "}
            <Link to="/jobs" className="text-accent hover:underline">
              任务列表
            </Link>{" "}
            查看与下载。
          </p>
        </section>
      </main>
      <Footer />
    </div>
  );
}
