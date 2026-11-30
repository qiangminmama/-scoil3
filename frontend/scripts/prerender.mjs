import { readFileSync, writeFileSync, mkdirSync } from "node:fs";
import { dirname, join } from "node:path";

const SITE = "https://scoil3.com";
const PAGES = [
  ["/", "Scoil3 三维工坊 - 照片生成 3D 模型", "上传一张照片或输入描述，自动重建带纹理的 3D 模型，支持导出 GLB、在线浏览与 3DGS 场景。"],
  ["/features", "功能 - Scoil3 三维工坊", "照片重建、提示词生成三维场景、OpenMVS 网格导出、3DGS 高斯泼溅预览。"],
  ["/pricing", "价格 - Scoil3 三维工坊", "按需计费的三维重建服务，支持本机与自托管部署。"],
  ["/quickstart", "快速开始 - Scoil3 三维工坊", "三步完成一次重建：准备素材、提交任务、下载 GLB。"],
  ["/gallery", "作品展示 - Scoil3 三维工坊", "用真实照片重建的建筑、器物与环境三维模型示例。"],
  ["/jobs", "任务列表 - Scoil3 三维工坊", "查看三维重建任务的状态、日志与产物。"],
  ["/generate", "从提示词生成 3D - Scoil3 三维工坊", "输入场景描述，生成多视角参考图并重建为带纹理的三维模型。"],
  ["/worlds", "三维世界 - Scoil3 三维工坊", "在线浏览重建生成的 3D 网格与 3DGS 场景。"],
  ["/map-3d", "地图三维 - Scoil3 三维工坊", "用地图数据生成带地形与建筑的三维场景。"],
];

const template = readFileSync("dist/index.html", "utf8");

for (const [route, title, desc] of PAGES) {
  const html = template
    .replace(/<title>[\s\S]*?<\/title>/, `<title>${title}</title>`)
    .replace(/<meta\s+name="description"[\s\S]*?\/>/, `<meta name="description" content="${desc}" />`)
    .replace("</head>", `    <link rel="canonical" href="${SITE}${route}" />
    <meta property="og:title" content="${title}" />
    <meta property="og:description" content="${desc}" />
    <meta property="og:url" content="${SITE}${route}" />
    <meta property="og:type" content="website" />
    <meta name="twitter:card" content="summary_large_image" />
    <script type="application/ld+json">{"@context":"https://schema.org","@type":"SoftwareApplication","name":"Scoil3 三维工坊","applicationCategory":"DesignApplication","operatingSystem":"Web","url":"${SITE}${route}","description":"${desc}"}</script>
  </head>`)
    .replace('<div id="root"></div>', `<div id="root"></div>
    <noscript><h1>${title}</h1><p>${desc}</p></noscript>`);

  const out = route === "/" ? "dist/index.html" : join("dist", route, "index.html");
  mkdirSync(dirname(out), { recursive: true });
  writeFileSync(out, html, "utf8");
  console.log("prerendered", route);
}
