import { renderToString } from "react-dom/server";
import { StaticRouter } from "react-router-dom/server";
import type { ComponentType } from "react";
import { I18nProvider } from "./i18n";
import Home from "./pages/Home";
import Features from "./pages/Features";
import Gallery from "./pages/Gallery";
import Pricing from "./pages/Pricing";
import QuickStart from "./pages/QuickStart";
import GenerateModel from "./pages/GenerateModel";
import MapWorld from "./pages/MapWorld";
import JobsPage from "./pages/Jobs";
import WorldsSoon from "./pages/WorldsSoon";
import Studio from "./pages/Studio";
import NotFound from "./pages/NotFound";
import Faq from "./pages/Faq";

const ROUTES: Record<string, ComponentType> = {
  "/": Home,
  "/features": Features,
  "/gallery": Gallery,
  "/pricing": Pricing,
  "/faq": Faq,
  "/quickstart": QuickStart,
  "/generate": GenerateModel,
  "/map-3d": MapWorld,
  "/jobs": JobsPage,
  "/worlds": WorldsSoon,
  "/studio": Studio,
  "/404": NotFound,
};

/**
 * Static markup for a single route, consumed by scripts/prerender.mjs at build
 * time. The browser boots with createRoot() and replaces this markup, so no
 * hydration pass is required.
 */
export function render(url: string): string {
  const path = (url.split("?")[0] || "/").replace(/\/+$/, "") || "/";
  const Page = ROUTES[path] ?? NotFound;
  return renderToString(
    <I18nProvider>
      <StaticRouter location={path}>
        <Page />
      </StaticRouter>
    </I18nProvider>,
  );
}

export { ROUTES };
