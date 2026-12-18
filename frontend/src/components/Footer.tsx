import { Link } from "react-router-dom";
import { useI18n } from "../i18n";

const COLS: { head: string; links: { label: string; to?: string; href?: string }[] }[] = [
  {
    head: "产品",
    links: [
      { label: "3D 工作台", to: "/studio" },
      { label: "功能", to: "/features" },
      { label: "资产画廊", to: "/gallery" },
      { label: "快速开始", to: "/quickstart" },
    ],
  },
  {
    head: "管线",
    links: [
      { label: "COLMAP 配准", href: "https://colmap.github.io/" },
      { label: "OpenMVS 稠密/网格", href: "https://github.com/cdcseacave/openMVS" },
      { label: "three.js 渲染", href: "https://threejs.org/" },
      { label: "glTF 2.0 规范", href: "https://registry.khronos.org/glTF/specs/2.0/glTF-2.0.html" },
    ],
  },
  {
    head: "质量与验证",
    links: [
      { label: "质量原则", to: "/features#principles" },
      { label: "几何报告说明", to: "/quickstart#report" },
      { label: "TIP3D 基准", to: "/quickstart#bench" },
    ],
  },
  {
    head: "关于",
    links: [
      { label: "定价", to: "/pricing" },
      { label: "常见问题", to: "/faq" },
      { label: "关于 Scoil3", to: "/quickstart#about" },
    ],
  },
];

export default function Footer() {
  const { t } = useI18n();
  return (
    <footer className="border-t border-white/5 py-14">
      <div className="max-w-6xl mx-auto px-6 grid md:grid-cols-5 gap-8">
        <div className="md:col-span-2">
          <div className="flex items-center gap-2.5 font-bold mb-3">
            <span className="w-5 h-5 rounded-md accent-gradient inline-block" />
            Scoil3
          </div>
          <p className="text-slate-400 text-sm leading-relaxed max-w-xs">
            {t("Scoil3 三维工坊：照片生成 3D 模型 — Pixal3D 单图重建、PBR 贴图与重投影、自动绑定动画、GLB 导出。")}
          </p>
          <div className="mt-4 font-mono text-xs text-slate-400">
            Pixal3D · ComfyUI · UniRig · three.js · React · FastAPI
          </div>
        </div>
        {COLS.map((col) => (
          <div key={t(col.head)}>
            <div className="text-slate-300 font-semibold text-sm mb-3">{t(col.head)}</div>
            <ul className="space-y-2 text-sm">
              {col.links.map((l) => (
                <li key={t(l.label)}>
                  {l.to ? (
                    <Link to={l.to} className="text-slate-400 hover:text-slate-200 transition-colors">
                      {t(l.label)}
                    </Link>
                  ) : l.href ? (
                    <a
                      href={l.href}
                      target="_blank"
                      rel="noreferrer"
                      className="text-slate-400 hover:text-slate-200 transition-colors"
                    >
                      {t(l.label)} ↗
                    </a>
                  ) : (
                    <span className="text-slate-400">{t(l.label)}</span>
                  )}
                </li>
              ))}
            </ul>
          </div>
        ))}
      </div>
      <div className="max-w-6xl mx-auto px-6 mt-10 pt-6 border-t border-white/5 text-xs text-slate-400 flex justify-between">
        <span>{t("© 2026 Scoil3")}</span>
        <span>{t("主区域 US West (Phoenix)")}</span>
      </div>
    </footer>
  );
}
