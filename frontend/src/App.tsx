import { Component, ReactNode, Suspense, lazy } from "react";
import { Navigate, Route, Routes } from "react-router-dom";
import { I18nProvider } from "./i18n";
import { SeoManager } from "./seo";
import Home from "./pages/Home";
import { SupportFab } from "./components/ContactModal";

// Route-level code splitting keeps three.js, the studio, and the billing pages
// out of the first request. Home itself stays eager: it is the landing page.
const Studio = lazy(() => import("./pages/Studio"));
const Features = lazy(() => import("./pages/Features"));
const Gallery = lazy(() => import("./pages/Gallery"));
const Pricing = lazy(() => import("./pages/Pricing"));
const SignUp = lazy(() => import("./pages/SignUp"));
const QuickStart = lazy(() => import("./pages/QuickStart"));
const EmbedView = lazy(() => import("./pages/Embed"));
const PayReturn = lazy(() => import("./pages/PayReturn"));
const ForgotPassword = lazy(() => import("./pages/ForgotPassword"));
const ResetPassword = lazy(() => import("./pages/ResetPassword"));
const VerifyEmail = lazy(() => import("./pages/VerifyEmail"));
const GenerateModel = lazy(() => import("./pages/GenerateModel"));
const MapWorld = lazy(() => import("./pages/MapWorld"));
const JobsPage = lazy(() => import("./pages/Jobs"));
const WorldsSoon = lazy(() => import("./pages/WorldsSoon"));
const Admin = lazy(() => import("./pages/Admin"));
const NotFound = lazy(() => import("./pages/NotFound"));
const Faq = lazy(() => import("./pages/Faq"));

function RouteLoading() {
  return (
    <div className="fixed inset-0 grid place-items-center bg-[#0b0e14] text-sm text-slate-500">
      正在加载…
    </div>
  );
}

class ErrorBoundary extends Component<
  { children: ReactNode },
  { failed: boolean }
> {
  state = { failed: false };

  static getDerivedStateFromError() {
    return { failed: true };
  }

  componentDidCatch(error: Error, info: { componentStack?: string | null }) {
    // Log the diagnostic locally and keep it out of the rendered page.
    console.error("unhandled application error", error, info.componentStack);
  }

  render() {
    if (!this.state.failed) return this.props.children;
    return (
      <div className="min-h-screen grid place-items-center bg-[#0b0e14] px-6 text-slate-200">
        <div className="w-full max-w-md text-center">
          <p className="text-[11px] font-mono tracking-[.22em] text-slate-500">
            SCOIL3 · 3D STUDIO
          </p>
          <h1 className="mt-5 text-2xl font-bold">页面加载出了点问题</h1>
          <p className="mt-3 text-sm leading-relaxed text-slate-400">
            错误已被捕获，其他功能不受影响。刷新页面通常可以恢复；如果问题持续，请通过右下角客服入口联系我们。
          </p>
          <div className="mt-7 flex flex-wrap justify-center gap-3">
            <button
              type="button"
              onClick={() => window.location.reload()}
              className="rounded-xl accent-gradient px-5 py-2.5 text-sm font-semibold text-white transition hover:brightness-110"
            >
              刷新页面
            </button>
            <a
              href="/"
              className="rounded-xl border border-white/15 px-5 py-2.5 text-sm text-slate-300 transition hover:bg-white/5"
            >
              返回首页
            </a>
          </div>
        </div>
      </div>
    );
  }
}

export default function App() {
  return (
    <I18nProvider>
      <ErrorBoundary>
        <SeoManager />
        <Suspense fallback={<RouteLoading />}>
          <Routes>
            <Route path="/" element={<Home />} />
            <Route path="/studio" element={<Studio />} />
            <Route path="/generate" element={<GenerateModel />} />
            <Route path="/multi-view" element={<Navigate to="/generate" replace />} />
            <Route path="/map-3d" element={<MapWorld />} />
            <Route path="/worlds" element={<WorldsSoon />} />
            <Route path="/local-world" element={<Navigate to="/worlds" replace />} />
            <Route path="/features" element={<Features />} />
            <Route path="/jobs" element={<JobsPage />} />
            <Route path="/gallery" element={<Gallery />} />
            <Route path="/pricing" element={<Pricing />} />
            <Route path="/faq" element={<Faq />} />
            <Route path="/signup" element={<SignUp />} />
            <Route path="/quickstart" element={<QuickStart />} />
            <Route path="/embed/:jobId" element={<EmbedView />} />
            <Route path="/pay/return" element={<PayReturn />} />
            <Route path="/forgot" element={<ForgotPassword />} />
            <Route path="/reset" element={<ResetPassword />} />
            <Route path="/verify" element={<VerifyEmail />} />
            <Route path="/admin" element={<Admin />} />
            <Route path="*" element={<NotFound />} />
          </Routes>
          {/* support floating button: hidden inside Studio (full-screen app) and Embed */}
          <Routes>
            <Route path="/studio" element={null} />
            <Route path="/generate" element={null} />
            <Route path="/worlds" element={null} />
            <Route path="/local-world" element={null} />
            <Route path="/embed/:jobId" element={null} />
            <Route path="/admin" element={null} />
            <Route path="*" element={<SupportFab />} />
          </Routes>
        </Suspense>
      </ErrorBoundary>
    </I18nProvider>
  );
}
