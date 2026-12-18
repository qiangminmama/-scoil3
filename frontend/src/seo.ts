import { useEffect } from "react";
import { useLocation } from "react-router-dom";
import data from "./seo-data.json";

export interface PageMeta {
  path: string;
  crumb?: string;
  title: string;
  description: string;
  keywords?: string;
  robots: string;
  changefreq?: string;
  priority?: string;
  inSitemap?: boolean;
  canonical?: boolean;
  ssr?: boolean;
  fileName?: string;
}

export interface SiteMeta {
  url: string;
  name: string;
  shortName: string;
  locale: string;
  language: string;
  description: string;
  image: string;
  imageAlt: string;
  imageWidth: number;
  imageHeight: number;
  lastmod: string;
}

export const SITE = data.site as SiteMeta;
export const PAGES = data.pages as PageMeta[];

/** Public routes that are rendered by the React SPA but not listed in seo-data. */
const EXTRA_ROUTES: Record<string, PageMeta> = {
  "/local-world": {
    path: "/worlds",
    title: "3D 世界｜3DGS 场景浏览与分享（即将开放）– Scoil3",
    description: "Scoil3 3D 世界板块即将开放：在线漫游重建生成的 3D 网格与 3DGS 高斯泼溅场景，支持只读分享、协作标注与多资产世界编排。",
    robots: "index, follow",
    canonical: false,
  },
};

function normalize(pathname: string): string {
  if (!pathname || pathname === "/") return "/";
  return pathname.replace(/\/+$/, "") || "/";
}

export function resolveMeta(pathname: string): PageMeta {
  const path = normalize(pathname);
  if (path === "/embed" || path.startsWith("/embed/")) {
    return PAGES.find((p) => p.path === "/embed") as PageMeta;
  }
  const exact = PAGES.find((p) => p.path === path);
  if (exact) return exact;
  if (EXTRA_ROUTES[path]) return EXTRA_ROUTES[path];
  return PAGES.find((p) => p.path === "/404") as PageMeta;
}

function upsertMeta(attr: "name" | "property", key: string, content?: string | null) {
  if (typeof document === "undefined") return;
  let el = document.head.querySelector<HTMLMetaElement>(`meta[${attr}="${key}"]`);
  if (!content) {
    el?.remove();
    return;
  }
  if (!el) {
    el = document.createElement("meta");
    el.setAttribute(attr, key);
    document.head.appendChild(el);
  }
  el.setAttribute("content", content);
}

function upsertCanonical(href?: string | null) {
  if (typeof document === "undefined") return;
  let el = document.head.querySelector<HTMLLinkElement>('link[rel="canonical"]');
  if (!href) {
    el?.remove();
    return;
  }
  if (!el) {
    el = document.createElement("link");
    el.rel = "canonical";
    document.head.appendChild(el);
  }
  el.href = href;
}

/** Apply route metadata to the live document (client-side navigation). */
export function applySeo(meta: PageMeta) {
  if (typeof document === "undefined") return;
  const url = meta.canonical === false ? null : `${SITE.url}${meta.path === "/" ? "/" : meta.path}`;
  const image = `${SITE.url}${SITE.image}`;
  const isNotFound = meta.path === "/404";

  document.title = meta.title;
  upsertMeta("name", "description", meta.description);
  upsertMeta("name", "robots", isNotFound ? "noindex, nofollow" : meta.robots);
  upsertMeta("name", "keywords", meta.keywords);
  upsertCanonical(url);

  upsertMeta("property", "og:site_name", SITE.name);
  upsertMeta("property", "og:locale", SITE.locale);
  upsertMeta("property", "og:type", "website");
  upsertMeta("property", "og:title", meta.title);
  upsertMeta("property", "og:description", meta.description);
  upsertMeta("property", "og:url", url);
  upsertMeta("property", "og:image", image);
  upsertMeta("property", "og:image:width", String(SITE.imageWidth));
  upsertMeta("property", "og:image:height", String(SITE.imageHeight));
  upsertMeta("property", "og:image:alt", SITE.imageAlt);

  upsertMeta("name", "twitter:card", "summary_large_image");
  upsertMeta("name", "twitter:title", meta.title);
  upsertMeta("name", "twitter:description", meta.description);
  upsertMeta("name", "twitter:image", image);
  upsertMeta("name", "twitter:image:alt", SITE.imageAlt);
}

/** Keeps <head> in sync when navigating inside the SPA. */
export function SeoManager() {
  const { pathname } = useLocation();
  useEffect(() => {
    applySeo(resolveMeta(pathname));
  }, [pathname]);
  return null;
}
