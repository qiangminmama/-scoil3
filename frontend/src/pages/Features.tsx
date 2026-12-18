import { Link } from "react-router-dom";
import { useI18n } from "../i18n";
import Nav from "../components/Nav";
import Footer from "../components/Footer";
import {
  Box,
  Palette,
  Ruler,
  FileDown,
  Code2,
  ScanLine,
  ShieldCheck,
} from "lucide-react";

const SECTIONS = [
  {
    icon: ScanLine,
    head: "重建管线",
    sub: "从照片到网格",
    items: [
      ["多视角配准", "COLMAP SIFT 特征 + 束调整,100/100 全配准实测"],
      ["稠密深度", "OpenMVS 深度图融合,可调分辨率与融合视图数"],
      ["网格化双路径", "标准 Delaunay 图割(连通优先)/ 自研 GPU Surface Nets(速度优先)"],
      ["分辨率旋钮", "去畸变 / 深度 / 特征三级上限全部可调,管线不吃掉你的像素"],
    ],
  },
  {
    icon: Box,
    head: "网格与场景",
    sub: "在工作台里编排",
    items: [
      ["多模型编排", "多件资产同场景摆放,变换操纵杆 + 数值面板"],
      ["素模 / 线框 / 原材质", "一键切换检查几何与拓扑"],
      ["组合导出 GLB", "场景连同变换一起导出,UE / Blender / three.js 直接用"],
      ["场景持久化", "布局保存在本地,刷新不丢"],
    ],
  },
  {
    icon: Palette,
    head: "材质与灯光",
    sub: "PBR 实时预览",
    items: [
      ["PBR 材质编辑", "基色 / 粗糙度 / 金属度实时调整"],
      ["灯光面板", "主灯强度与颜色、环境亮度滑杆"],
      ["环境光照", "PMREM 房间环境,物理正确衰减"],
      ["ACES 色调映射", "电影级曲线,所见即所得"],
    ],
  },
  {
    icon: Ruler,
    head: "质量与测量",
    sub: "工程视角",
    items: [
      ["两点测量", "点击两点实时读取距离(模型单位)"],
      ["几何报告", "面数 / UV 覆盖 / 退化面 / 碎片数随任务交付"],
      ["重建对比", "同一主体不同参数的重建并排对比"],
      ["位姿卫生哨兵", "垃圾位姿视图自动剔除并记录"],
    ],
  },
];

const EXPORTS = [
  { name: "GLB (glTF 2.0)", note: "UE5 / Unity / Blender / three.js", tag: "已支持" },
  { name: "PNG 视图截图", note: "当前相机一帧", tag: "已支持" },
  { name: "嵌入 iframe", note: "像 Spline 一样嵌入任意网页", tag: "已支持" },
  { name: "USDZ (AR 快速预览)", note: "iOS AR", tag: "规划中" },
  { name: "FBX", note: "传统 DCC 交换", tag: "规划中" },
];

const SPECS = [
  ["输入", "3~150 张 jpg/png(每张 ≤25MB)"],
  ["内部分辨率", "特征 3072 / 去畸变与深度 3072(全部可调)"],
  ["GPU", "NVIDIA V100 32GB(其他 CUDA 卡理论上兼容)"],
  ["输出", "GLB 2.0,16K 纹理图集,100% UV"],
  ["质量门槛", "零 issues 才标 completed;几何报告随任务交付"],
  ["尺度", "未接入实测参照前,scaleCalibrated 恒为 false"],
];

export default function Features() {
  const { t } = useI18n();
  return (
    <div className="min-h-screen page-bg text-slate-200">
      <Nav />
      <main id="main">
      <div className="pt-24 pb-8 max-w-6xl mx-auto px-6">
        <p className="text-accent font-mono text-sm mb-3">FEATURES</p>
        <h1 className="text-4xl md:text-5xl font-black tracking-tight">
          {t("照片到")} <span className="hero-gradient-text">{t("UE 级 3D 资产")}</span>{t("的全部能力")}
        </h1>
        <p className="mt-4 text-slate-400 max-w-2xl leading-relaxed">
          {t("重建、网格、材质、灯光、测量、导出——每一条都对应管线里真实存在、真实验证过的能力。不做期货,不做概念图。")}
        </p>
      </div>

      {SECTIONS.map((s, si) => (
        <section key={t(s.head)} className="max-w-6xl mx-auto px-6 py-10">
          <div className="flex items-center gap-3 mb-6">
            <div className="w-10 h-10 rounded-lg bg-accent/15 border border-accent/30 flex items-center justify-center">
              <s.icon className="text-accent" size={20} />
            </div>
            <div>
              <h2 className="text-2xl font-bold">{t(s.head)}</h2>
              <div className="text-slate-400 text-sm">{t(s.sub)}</div>
            </div>
          </div>
          <div className="grid md:grid-cols-2 lg:grid-cols-4 gap-4">
            {s.items.map(([title, body]) => (
              <div key={title} className="glass card-lift rounded-xl p-5 h-full">
                <div className="font-semibold mb-2 text-sm">{t(title)}</div>
                <div className="text-slate-400 text-xs leading-relaxed">{t(body)}</div>
              </div>
            ))}
          </div>
          {si === 0 && (
            <div className="mt-8 glass rounded-xl p-6">
              <div className="flex items-center gap-2 mb-4">
                <ShieldCheck className="text-accent" size={18} />
                <div className="font-semibold">{t("质量原则")}</div>
              </div>
              <div className="grid md:grid-cols-2 gap-x-8 gap-y-2 text-sm text-slate-400">
                <div>{t("· 多视图才进管线,单图只做概念预览")}</div>
                <div>{t("· 执行完成与质量通过是两个状态")}</div>
                <div>{t("· 垃圾位姿视图自动剔除并记录")}</div>
                <div>{t("· 未接入实测尺度前,scaleCalibrated 恒为 false")}</div>
              </div>
              <Link to="/quickstart" className="text-accent text-sm inline-flex items-center gap-1 mt-4 hover:underline">
                {t("快速开始")} →
              </Link>
            </div>
          )}
        </section>
      ))}

      {/* exports */}
      <section className="max-w-6xl mx-auto px-6 py-10">
        <div className="flex items-center gap-3 mb-6">
          <div className="w-10 h-10 rounded-lg bg-accent/15 border border-accent/30 flex items-center justify-center">
            <FileDown className="text-accent" size={20} />
          </div>
          <div>
            <h2 className="text-2xl font-bold">{t("导出与集成")}</h2>
            <div className="text-slate-400 text-sm">{t("交付格式与集成方式")}</div>
          </div>
        </div>
        <div className="glass rounded-xl divide-y divide-white/5">
          {EXPORTS.map((e) => (
            <div key={t(e.name)} className="flex items-center justify-between px-6 py-4">
              <div>
                <div className="font-semibold text-sm">{t(e.name)}</div>
                <div className="text-slate-400 text-xs mt-0.5">{t(e.note)}</div>
              </div>
              <span
                className={`text-xs px-2.5 py-1 rounded-full ${
                  e.tag === "已支持"
                    ? "bg-emerald-400/10 text-emerald-300"
                    : "bg-white/5 text-slate-400"
                }`}
              >
                {t(e.tag)}
              </span>
            </div>
          ))}
        </div>
      </section>

      {/* specs */}
      <section className="max-w-6xl mx-auto px-6 py-10 pb-20">
        <div className="flex items-center gap-3 mb-6">
          <div className="w-10 h-10 rounded-lg bg-accent/15 border border-accent/30 flex items-center justify-center">
            <Code2 className="text-accent" size={20} />
          </div>
          <div>
            <h2 className="text-2xl font-bold">{t("技术规格")}</h2>
          </div>
        </div>
        <div className="glass rounded-xl divide-y divide-white/5">
          {SPECS.map(([k, v]) => (
            <div key={t(k)} className="grid grid-cols-3 md:grid-cols-6 px-6 py-3.5 text-sm">
              <div className="text-slate-400">{t(k)}</div>
              <div className="col-span-2 md:col-span-5 text-slate-300 font-mono text-xs">{t(v)}</div>
            </div>
          ))}
        </div>
        <div className="mt-10 glass rounded-2xl p-10 flex flex-col md:flex-row items-start md:items-center justify-between gap-6">
          <div>
            <h3 className="text-xl font-bold mb-1">{t("打开工作台亲自验证")}</h3>
            <p className="text-slate-400 text-sm">
              {t("每一条上面列的能力,都能在浏览器里当场试。")}
            </p>
          </div>
          <Link
            to="/studio"
            className="px-6 py-3 rounded-xl accent-gradient text-white font-semibold hover:brightness-110 transition whitespace-nowrap"
          >
            {t("进入 Studio")} →
          </Link>
        </div>
      </section>

      </main>

      <Footer />
    </div>
  );
}
