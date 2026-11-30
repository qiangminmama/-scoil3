import { Component, ReactNode, Suspense, lazy } from "react";
import { Route, Routes } from "react-router-dom";
import { I18nProvider } from "./i18n";
import Home from "./pages/Home";
import Studio from "./pages/Studio";
import Features from "./pages/Features";
import Gallery from "./pages/Gallery";
import Pricing from "./pages/Pricing";
import QuickStart from "./pages/QuickStart";
import EmbedView from "./pages/Embed";
import GenerateModel from "./pages/GenerateModel";
import MultiView from "./pages/MultiView";
import MapWorld from "./pages/MapWorld";
import JobsPage from "./pages/Jobs";
import { SupportFab } from "./components/ContactModal";

// The 3D world viewer is lazy-loaded so the marketing pages stay fast.
const LocalWorld = lazy(() => import("./pages/LocalWorld"));

class ErrorBoundary extends Component<
  { children: ReactNode },
  { err: string | null }
> {
  state = { err: null as string | null };
  static getDerivedStateFromError(e: Error) {
    return {
      err:
        e.message +
        "\n\n" +
        (e.stack || "")
          .split("\n")
          .slice(0, 6)
          .join("\n"),
    };
  }
  render() {
    if (this.state.err) {
      return (
        <pre
          style={{
            padding: 24,
            whiteSpace: "pre-wrap",
            color: "#ff8b9e",
            fontSize: 13,
            fontFamily: "monospace",
          }}
        >
          {this.state.err}
        </pre>
      );
    }
    return this.props.children;
  }
}

export default function App() {
  return (
    <I18nProvider>
      <ErrorBoundary>
        <Routes>
          <Route path="/" element={<Home />} />
          <Route path="/studio" element={<Studio />} />
          <Route path="/generate" element={<GenerateModel />} />
          <Route path="/multi-view" element={<MultiView />} />
          <Route path="/map-3d" element={<MapWorld />} />
          <Route
            path="/worlds"
            element={
              <Suspense
                fallback={
                  <div className="fixed inset-0 grid place-items-center bg-[#0b0e14] text-sm text-slate-500">
                    正在加载重建视图…
                  </div>
                }
              >
                <LocalWorld />
              </Suspense>
            }
          />
          <Route
            path="/local-world"
            element={
              <Suspense
                fallback={
                  <div className="fixed inset-0 grid place-items-center bg-[#0b0e14] text-sm text-slate-500">
                    正在加载本地重建…
                  </div>
                }
              >
                <LocalWorld />
              </Suspense>
            }
          />
          <Route path="/features" element={<Features />} />
          <Route path="/jobs" element={<JobsPage />} />
          <Route path="/gallery" element={<Gallery />} />
          <Route path="/pricing" element={<Pricing />} />
          <Route path="/quickstart" element={<QuickStart />} />
          <Route path="/embed/:jobId" element={<EmbedView />} />
          <Route path="*" element={<Home />} />
        </Routes>
        {/* support floating button: hidden inside Studio (full-screen app) and Embed */}
        <Routes>
          <Route path="/studio" element={null} />
          <Route path="/generate" element={null} />
          <Route path="/worlds" element={null} />
          <Route path="/local-world" element={null} />
          <Route path="/embed/:jobId" element={null} />
          <Route path="*" element={<SupportFab />} />
        </Routes>
      </ErrorBoundary>
    </I18nProvider>
  );
}
