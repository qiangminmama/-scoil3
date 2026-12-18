import { Link } from "react-router-dom";
import { ArrowRight, Compass, FileQuestion, Home as HomeIcon } from "lucide-react";
import Nav from "../components/Nav";
import Footer from "../components/Footer";

export default function NotFound() {
  return (
    <div className="min-h-screen page-bg text-slate-200">
      <Nav />
      <main id="main" className="relative overflow-hidden pt-14">
        <div className="pointer-events-none absolute inset-0 grid-bg" />
        <div
          className="pointer-events-none absolute inset-0"
          style={{
            background:
              "radial-gradient(45% 55% at 25% 15%, rgba(108,140,255,.16), transparent 65%), radial-gradient(35% 45% at 85% 85%, rgba(176,108,255,.12), transparent 65%)",
          }}
        />
        <section className="relative mx-auto flex min-h-[calc(100vh-3.5rem)] max-w-4xl flex-col items-center justify-center px-5 py-20 text-center md:px-6">
          <span className="inline-flex items-center gap-2 rounded-full border border-white/10 bg-white/[.04] px-3 py-1 font-mono text-xs text-slate-300">
            <FileQuestion size={13} className="text-accent" /> 404
          </span>
          <h1 className="mt-6 text-4xl font-black tracking-tight md:text-5xl">
            页面不存在<span className="hero-gradient-text">或已被移动</span>
          </h1>
          <p className="mx-auto mt-5 max-w-xl text-sm leading-relaxed text-slate-400 md:text-base">
            你访问的链接可能已失效。可以返回首页，或直接上传照片生成带 PBR 贴图的 3D 模型。
          </p>
          <div className="mt-9 flex flex-wrap items-center justify-center gap-3">
            <Link to="/generate" className="btn-primary">
              <Compass size={15} /> 去生成 3D 模型 <ArrowRight size={14} />
            </Link>
            <Link to="/" className="btn-ghost">
              <HomeIcon size={15} /> 返回首页
            </Link>
            <Link to="/gallery" className="btn-ghost">
              浏览作品画廊
            </Link>
          </div>
        </section>
      </main>
      <Footer />
    </div>
  );
}
