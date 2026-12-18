import { Component, ReactNode, Suspense, lazy, useEffect, useState } from "react";
import { Play } from "lucide-react";

const LazyCarousel = lazy(() => import("./HeroCarousel"));

export interface ShowcaseItem {
  id: string;
  title: string;
  meta: string;
}

const POSTER = "/models/hero-poster.jpg";

class CarouselBoundary extends Component<{ children: ReactNode }, { failed: boolean }> {
  state = { failed: false };

  static getDerivedStateFromError() {
    return { failed: true };
  }

  componentDidCatch(error: Error) {
    console.error("hero showcase failed", error);
  }

  render() {
    return this.state.failed ? null : this.props.children;
  }
}

/**
 * Homepage hero: auto-loads a live carousel of real generated models on
 * desktop once the list is available; small screens keep the poster until
 * the visitor taps to load the 3D chunk.
 */
export default function HeroShowcase({ items }: { items: ShowcaseItem[] }) {
  const [show3D, setShow3D] = useState(false);
  const hasModels = items.length > 0;

  useEffect(() => {
    if (!hasModels || show3D) return;
    if (window.innerWidth < 768) return;
    const timer = window.setTimeout(() => setShow3D(true), 700);
    return () => window.clearTimeout(timer);
  }, [hasModels, show3D]);

  return (
    <div className="relative rounded-3xl overflow-hidden border border-white/12 bg-charcoal-surface/40 aspect-[4/3] shadow-2xl backdrop-blur-xl">
      <div className="pointer-events-none absolute inset-0 z-10 rounded-3xl border border-white/10 [mask-image:linear-gradient(180deg,white,transparent_45%)]" />
      <img
        src={POSTER}
        alt="Scoil3 生成的带 PBR 贴图的 3D 模型预览"
        width={960}
        height={720}
        decoding="async"
        className={`absolute inset-0 h-full w-full object-cover transition-opacity duration-700 ${
          show3D && hasModels ? "opacity-0" : "opacity-100"
        }`}
      />
      <div className="absolute inset-0 bg-gradient-to-t from-black/55 via-transparent to-black/10" />

      {!show3D && (
        <button
          type="button"
          onClick={() => setShow3D(true)}
          className="group absolute inset-0 flex items-center justify-center focus:outline-none focus-visible:ring-2 focus-visible:ring-accent"
        >
          <span className="inline-flex items-center gap-2 rounded-full border border-white/20 bg-black/45 px-4 py-2 text-xs font-medium text-slate-100 backdrop-blur-sm transition group-hover:bg-black/60 group-hover:border-white/35">
            <Play size={13} className="fill-current" />
            点击查看 3D 作品
          </span>
        </button>
      )}

      {show3D && hasModels && (
        <CarouselBoundary>
          <Suspense
            fallback={
              <div className="absolute inset-0 grid place-items-center bg-charcoal/60 text-xs text-slate-400">
                正在加载 3D 作品…
              </div>
            }
          >
            <LazyCarousel items={items} />
          </Suspense>
        </CarouselBoundary>
      )}

      {show3D && !hasModels && (
        <div className="absolute inset-0 grid place-items-center bg-charcoal/40 text-xs text-slate-400">
          暂无已完成的作品
        </div>
      )}
    </div>
  );
}
