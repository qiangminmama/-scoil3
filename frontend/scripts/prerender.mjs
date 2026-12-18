// Static pre-rendering for the public routes.
//
// `vite build` emits the client bundle (dist/) and `vite build --ssr` emits
// dist-ssr/entry-server.js. This script renders each public route to real
// markup with react-dom/server, injects per-route metadata + JSON-LD into the
// HTML shell, and writes sibling *.html files so nginx can serve clean URLs
// while returning a real 404 for unknown paths.
import { mkdirSync, readFileSync, rmSync, writeFileSync } from "node:fs";
import { dirname, join, resolve } from "node:path";
import { fileURLToPath, pathToFileURL } from "node:url";

const HERE = dirname(fileURLToPath(import.meta.url));
const ROOT = resolve(HERE, "..");
const DIST = join(ROOT, "dist");
const SSR_ENTRY = join(ROOT, "dist-ssr", "entry-server.js");

const seo = JSON.parse(readFileSync(join(ROOT, "src", "seo-data.json"), "utf8"));
const FAQ = JSON.parse(readFileSync(join(ROOT, "src", "faq.json"), "utf8"));
const SITE = seo.site;
const PAGES = seo.pages;

if (!SITE || !Array.isArray(PAGES)) {
  throw new Error("seo-data.json must contain site and pages");
}

// Mirror of the live billing plans. Keep in sync with app/site_config.py
// defaults; these power the Offer nodes in JSON-LD only.
const PLANS = [
  { name: "体验包", credits: 3, price: "2.90", note: "先做 3 个场景，验证效果" },
  { name: "标准包", credits: 12, price: "9.90", note: "最常买的一档，约 ¥0.82 / 次" },
  { name: "工作室包", credits: 40, price: "29.90", note: "批量交付，单价最低" },
];

const HOWTO_STEPS = [
  {
    name: "拍摄与上传",
    text: "环绕主体拍摄 20~150 张照片（重叠 70% 以上，主体静止，光照均匀），打开工作台拖入全部照片。",
  },
  {
    name: "云端 GPU 重建",
    text: "任务进入队列后由 GPU runner 全自动执行，阶段进度实时可见，完成后资产进入资产库并附带几何报告。",
  },
  {
    name: "工作台编排与导出",
    text: "在资产库将模型添加到场景，用操纵杆调整位置、旋转与缩放，切换素模/线框检查，导出场景 GLB 用于 UE5、Blender 或 three.js。",
  },
  {
    name: "质量验收（可选）",
    text: "查看几何报告中的面数、UV 覆盖、退化面与碎片组件数，对照实拍照片检查视觉完整性，必要时用标定参照物换算实测尺度。",
  },
];

const esc = (value) =>
  String(value)
    .replace(/&/g, "&amp;")
    .replace(/</g, "&lt;")
    .replace(/>/g, "&gt;")
    .replace(/"/g, "&quot;");

const jsonForScript = (value) => JSON.stringify(value).replace(/</g, "\\u003c");

const siteUrl = SITE.url.replace(/\/$/, "");
const canonicalOf = (page) => `${siteUrl}${page.path === "/" ? "/" : page.path}`;

function buildJsonLd(page, canonical) {
  const graph = [
    {
      "@type": "Organization",
      "@id": `${siteUrl}/#organization`,
      name: SITE.name,
      alternateName: SITE.shortName,
      url: `${siteUrl}/`,
      logo: {
        "@type": "ImageObject",
        url: `${siteUrl}/favicon.svg`,
      },
    },
    {
      "@type": "WebSite",
      "@id": `${siteUrl}/#website`,
      url: `${siteUrl}/`,
      name: SITE.name,
      alternateName: SITE.shortName,
      inLanguage: SITE.language,
      publisher: { "@id": `${siteUrl}/#organization` },
    },
    {
      "@type": "SoftwareApplication",
      "@id": `${siteUrl}/#software`,
      name: SITE.name,
      applicationCategory: "DesignApplication",
      applicationSubCategory: "AI 3D Model Generator",
      operatingSystem: "Web",
      url: `${siteUrl}/`,
      description: SITE.description,
      image: `${siteUrl}${SITE.image}`,
      inLanguage: SITE.language,
      featureList: [
        "单张照片生成 3D 模型",
        "Pixal3D GPU 推理与 PBR 贴图重投影",
        "自动绑定骨骼与动画",
        "浏览器 3D 工作台查看与编排",
        "GLB 导出（UE / Blender / three.js）",
        "地图高程与 OSM 建筑生成 3D 场景",
      ],
      offers: PLANS.map((plan) => ({
        "@type": "Offer",
        name: `${plan.name}（${plan.credits} 次建场额度）`,
        description: plan.note,
        price: plan.price,
        priceCurrency: "CNY",
        url: `${siteUrl}/pricing`,
        availability: "https://schema.org/InStock",
      })),
      publisher: { "@id": `${siteUrl}/#organization` },
    },
  ];

  const webpage = {
    "@type": "WebPage",
    "@id": `${canonical}#webpage`,
    url: canonical,
    name: page.title,
    description: page.description,
    isPartOf: { "@id": `${siteUrl}/#website` },
    about: { "@id": `${siteUrl}/#software` },
    primaryImageOfPage: {
      "@type": "ImageObject",
      url: `${siteUrl}${SITE.image}`,
      width: SITE.imageWidth,
      height: SITE.imageHeight,
      caption: SITE.imageAlt,
    },
    inLanguage: SITE.language,
    dateModified: SITE.lastmod,
  };

  if (page.path !== "/" && page.crumb) {
    webpage.breadcrumb = { "@id": `${canonical}#breadcrumb` };
    graph.push({
      "@type": "BreadcrumbList",
      "@id": `${canonical}#breadcrumb`,
      itemListElement: [
        { "@type": "ListItem", position: 1, name: "首页", item: `${siteUrl}/` },
        { "@type": "ListItem", position: 2, name: page.crumb, item: canonical },
      ],
    });
  }

  graph.push(webpage);

  if (page.path === "/pricing") {
    const faqId = `${canonical}#faq`;
    graph.push({
      "@type": "FAQPage",
      "@id": faqId,
      mainEntity: FAQ.map((item) => ({
        "@type": "Question",
        name: item.q,
        acceptedAnswer: { "@type": "Answer", text: item.a },
      })),
    });
  }

  if (page.path === "/quickstart") {
    graph.push({
      "@type": "HowTo",
      "@id": `${canonical}#howto`,
      name: "四步完成照片生成 3D 模型与 GLB 导出",
      description: page.description,
      inLanguage: SITE.language,
      step: HOWTO_STEPS.map((step, i) => ({
        "@type": "HowToStep",
        position: i + 1,
        name: step.name,
        text: step.text,
      })),
    });
  }

  return { "@context": "https://schema.org", "@graph": graph };
}

function buildHead(page) {
  const indexable = !page.robots.includes("noindex");
  const canonical = page.canonical === false ? null : canonicalOf(page);
  const image = `${siteUrl}${SITE.image}`;
  const lines = [];

  if (page.keywords) {
    lines.push(`<meta name="keywords" content="${esc(page.keywords)}" />`);
  }
  if (canonical) {
    lines.push(`<link rel="canonical" href="${esc(canonical)}" />`);
  }
  lines.push(`<meta property="og:site_name" content="${esc(SITE.name)}" />`);
  lines.push(`<meta property="og:locale" content="${esc(SITE.locale)}" />`);
  lines.push(`<meta property="og:type" content="website" />`);
  lines.push(`<meta property="og:title" content="${esc(page.title)}" />`);
  lines.push(`<meta property="og:description" content="${esc(page.description)}" />`);
  if (canonical) {
    lines.push(`<meta property="og:url" content="${esc(canonical)}" />`);
  }
  lines.push(`<meta property="og:image" content="${esc(image)}" />`);
  lines.push(`<meta property="og:image:type" content="image/jpeg" />`);
  lines.push(`<meta property="og:image:width" content="${SITE.imageWidth}" />`);
  lines.push(`<meta property="og:image:height" content="${SITE.imageHeight}" />`);
  lines.push(`<meta property="og:image:alt" content="${esc(SITE.imageAlt)}" />`);
  lines.push(`<meta name="twitter:card" content="summary_large_image" />`);
  lines.push(`<meta name="twitter:title" content="${esc(page.title)}" />`);
  lines.push(`<meta name="twitter:description" content="${esc(page.description)}" />`);
  lines.push(`<meta name="twitter:image" content="${esc(image)}" />`);
  lines.push(`<meta name="twitter:image:alt" content="${esc(SITE.imageAlt)}" />`);

  if (indexable && canonical) {
    lines.push(
      `<script type="application/ld+json">${jsonForScript(buildJsonLd(page, canonical))}</script>`,
    );
  }
  if (page.path === "/") {
    lines.push(
      `<link rel="preload" as="image" href="${esc(SITE.image)}" fetchpriority="high" />`,
    );
  }
  return lines.join("\n    ");
}

function buildSitemap() {
  const urls = PAGES.filter((p) => p.inSitemap && p.canonical !== false && !p.robots.includes("noindex"))
    .map((p) => {
      const parts = [`<loc>${esc(canonicalOf(p))}</loc>`];
      if (SITE.lastmod) parts.push(`<lastmod>${esc(SITE.lastmod)}</lastmod>`);
      if (p.changefreq) parts.push(`<changefreq>${esc(p.changefreq)}</changefreq>`);
      if (p.priority) parts.push(`<priority>${esc(p.priority)}</priority>`);
      return `  <url>${parts.join("")}</url>`;
    });
  return `<?xml version="1.0" encoding="UTF-8"?>
<urlset xmlns="http://www.sitemaps.org/schemas/sitemap/0.9">
${urls.join("\n")}
</urlset>
`;
}

function outputPath(route) {
  if (route === "/") return join(DIST, "index.html");
  return join(DIST, `${route.replace(/^\//, "")}.html`);
}

const template = readFileSync(join(DIST, "index.html"), "utf8");
let render = null;
try {
  ({ render } = await import(pathToFileURL(SSR_ENTRY).href));
} catch (err) {
  console.warn("SSR bundle unavailable, falling back to empty shells:", err.message);
}

for (const page of PAGES) {
  const out = outputPath(page.path);
  let body = "";
  if (page.ssr && render) {
    try {
      body = render(page.path);
    } catch (err) {
      console.error(`SSR failed for ${page.path}:`, err);
      body = "";
    }
  }

  let html = template;
  html = html.replace(/<title>[\s\S]*?<\/title>/, `<title>${esc(page.title)}</title>`);
  html = html.replace(
    /<meta\s+name="description"[\s\S]*?\/>/,
    `<meta name="description" content="${esc(page.description)}" />`,
  );
  html = html.replace(
    /<meta\s+name="keywords"[\s\S]*?\/>/,
    "",
  );
  // Keywords are emitted once inside the SEO head block (buildHead).
  html = html.replace(
    /<meta\s+name="robots"[\s\S]*?\/>/,
    `<meta name="robots" content="${esc(page.robots)}" />`,
  );
  html = html.replace(/<!--seo-head-->/, buildHead(page));
  html = html.replace('<div id="root"></div>', `<div id="root">${body}</div>`);

  mkdirSync(dirname(out), { recursive: true });
  // Clean a stale directory route (e.g. dist/pricing/) if one exists.
  if (page.path !== "/") {
    const maybeDir = join(DIST, page.path.replace(/^\//, ""));
    rmSync(maybeDir, { recursive: true, force: true });
  }
  writeFileSync(out, html, "utf8");
  console.log(
    `prerendered ${page.path} -> ${out.replace(ROOT + "\\", "").replace(ROOT + "/", "")}` +
      (body ? ` (${body.length} chars SSR)` : ""),
  );
}

const sitemapPath = join(DIST, "sitemap.xml");
writeFileSync(sitemapPath, buildSitemap(), "utf8");
console.log("wrote sitemap.xml");
