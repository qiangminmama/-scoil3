import { Link } from "react-router-dom";
import { useI18n } from "../i18n";
import Nav from "../components/Nav";
import Footer from "../components/Footer";
import { Camera, Cpu, Boxes, ScanLine } from "lucide-react";

const STEPS = [
  {
    icon: Camera,
    title: "1 · 拍摄与上传",
    body: [
      "环绕主体拍摄 20~150 张照片(重叠 70% 以上,主体静止,光照均匀)。",
      "打开工作台 → 上传图片重建 → 拖入全部照片。",
      "阶段进度实时可见:特征 → 匹配 → 建图 → 去畸变 → 稠密 → 网格 → 纹理。",
    ],
  },
  {
    icon: Cpu,
    title: "2 · 云端 GPU 重建",
    body: [
      "任务进入队列后由 runner 消费,V100 上全自动执行。",
      "完成后任务标记完成,资产自动进入资产库,带几何报告。",
      "若提示 Out of host capacity,说明云端算力被抢空——重试或换区。",
    ],
  },
  {
    icon: Boxes,
    title: "3 · 工作台编排与导出",
    body: [
      "在资产库点添加到场景,模型本地秒开。",
      "移动/旋转/缩放操纵杆编辑,素模检查几何,线框看拓扑。",
      "导出场景 GLB:直接拖进 UE5 / Blender,或用 three.js 打开。",
    ],
  },
  {
    icon: ScanLine,
    title: "4 · 质量验收(可选)",
    body: [
      "每件资产带几何报告:面数、UV 覆盖、退化面、碎片组件数。",
      "对照实拍照片检查视觉完整性;评估通过后才算真正交付。",
      "需要实测尺度时,用标定参照物重拍并在报告里记录换算系数。",
    ],
  },
];

export default function QuickStart() {
  const { t } = useI18n();
  return (
    <div className="min-h-screen page-bg text-slate-200">
      <Nav />
      <main id="main">
      <div className="pt-24 pb-8 max-w-4xl mx-auto px-6">
        <p className="text-accent font-mono text-sm mb-3">QUICKSTART</p>
        <h1 className="text-4xl md:text-5xl font-black tracking-tight">{t("快速开始")}</h1>
        <p className="mt-4 text-slate-400 max-w-2xl">
          {t("从照片到 UE 可用的 GLB 资产,四个步骤,全程网页操作。")}
        </p>
      </div>

      <div className="max-w-4xl mx-auto px-6 pb-10 space-y-5">
        {STEPS.map((s) => (
          <div key={t(s.title)} className="glass rounded-xl p-6 card-lift">
            <div className="flex items-center gap-3 mb-3">
              <s.icon className="text-accent" size={20} />
              <div className="font-bold">{t(s.title)}</div>
            </div>
            <ul className="space-y-1.5">
              {s.body.map((line: string, i: number) => (
                <li key={i} className="text-sm text-slate-400 leading-relaxed flex gap-2">
                  <span className="text-accent font-mono text-xs mt-0.5">›</span>
                  {t(line)}
                </li>
              ))}
            </ul>
          </div>
        ))}
      </div>

      {/* report explainer */}
      <div className="max-w-4xl mx-auto px-6 pb-10">
        <div id="report" className="glass rounded-xl p-6 card-lift">
          <div className="font-bold mb-3 text-accent">{t("如何读几何报告")}</div>
          <div className="grid md:grid-cols-2 gap-x-8 gap-y-3 text-sm">
            {[
              ["triangles", "交付三角面数。UE 静态网格建议 ≤ 数百万,超过可用减面工具"],
              ["uvTriangles", "带 UV 的三角面数。等于 triangles 才算纹理交付合格"],
              ["textureCount", "嵌入纹理数。0 = 灰模,不可直接进 UE 光照流程"],
              ["degenerateTriangles", "退化(零面积)面数。非 0 会标记 issues"],
              ["issues", "质量问题列表。空列表 = 本轮自动检查全部通过"],
              ["scaleCalibrated", "是否接入实测尺度。false = 单位为任意坐标单位"],
            ].map(([k, v]) => (
              <div key={k} className="flex gap-2">
                <span className="font-mono text-accent text-xs">{t(k)}</span>
                <span className="text-slate-400">{t(v)}</span>
              </div>
            ))}
          </div>
        </div>
      </div>

      {/* benchmark */}
      <div className="max-w-4xl mx-auto px-6 pb-10">
        <div id="bench" className="glass rounded-xl p-6 card-lift">
          <div className="font-bold mb-2 text-accent">{t("验证基准(TIP3D)")}</div>
          <p className="text-sm text-slate-400 leading-relaxed">
            {t("管线精度用公共基准 TIP3D 做客观验证:真实工业零件 + Keyence 激光扫描真值。通过基准后再谈工程交付。数据集已随项目本地化(data/benchmarks)。")}
          </p>
        </div>
      </div>

      {/* about */}
      <div className="max-w-4xl mx-auto px-6 pb-24">
        <div id="about" className="glass rounded-xl p-6 card-lift">
          <div className="font-bold mb-2">{t("关于本项目")}</div>
          <p className="text-sm text-slate-400 leading-relaxed">
            {t("Scoil3 是面向照片与提示词的三维重建工作台:后端用 FastAPI + SQLite 任务队列把重建任务派发到 GPU 主机执行,前端基于 React + R3F,重建结果可以在线浏览、校验并导出。")}
          </p>
          <Link to="/studio" className="text-accent text-sm inline-flex items-center gap-1 mt-4 hover:underline">
            {t("进入工作台开始第一次重建")} →
          </Link>
        </div>
      </div>

      </main>

      <Footer />
    </div>
  );
}
