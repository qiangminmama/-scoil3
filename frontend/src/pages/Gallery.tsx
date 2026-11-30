import { useEffect, useState } from "react";
import { Link } from "react-router-dom";
import { PackageCheck } from "lucide-react";
import { useI18n } from "../i18n";
import Nav from "../components/Nav";
import Footer from "../components/Footer";
import { api, parseResult, type Job } from "../api";

export default function Gallery() {
  const { t } = useI18n();
  const [jobs, setJobs] = useState<Job[]>([]);
  const [loading, setLoading] = useState(true);

  useEffect(() => {
    api
      .jobs()
      .then(setJobs)
      .catch(() => undefined)
      .finally(() => setLoading(false));
  }, []);

  const completed = jobs.filter((j) => j.status === "completed");

  return (
    <div className="min-h-screen bg-charcoal text-slate-200">
      <Nav />
      <div className="pt-24 pb-8 max-w-6xl mx-auto px-6">
        <p className="text-accent font-mono text-sm mb-3">GALLERY</p>
        <h1 className="text-4xl md:text-5xl font-black tracking-tight">{t("资产画廊")}</h1>
        <p className="mt-4 text-slate-400 max-w-2xl">
          {t("后端真实交付的重建资产。点击任一资产在工作台中打开;每件资产附带几何报告。")}
        </p>
      </div>

      <div className="max-w-6xl mx-auto px-6 pb-24">
        {loading ? (
          <div className="text-slate-500">{t("连接后端…")}</div>
        ) : completed.length === 0 ? (
          <div className="glass rounded-xl p-10 text-center text-slate-500">
            {t("暂无已完成任务 — 去")}{" "}
            <Link to="/studio" className="text-accent hover:underline">
              工作台
            </Link>{" "}
            {t("上传照片开始第一次重建")}
          </div>
        ) : (
          <div className="grid md:grid-cols-2 lg:grid-cols-3 gap-5">
            {completed.map((j) => {
              const res = parseResult(j);
              const g = res?.geometryReport;
              const comp = res?.componentReport;
              const tier = res?.qualityTier ?? "—";
              const model = res?.model ?? "—";
              return (
                <div
                  key={j.id}
                  className="glass card-lift rounded-2xl overflow-hidden h-full"
                >
                  {/* header visual */}
                  <div
                    className="h-32 relative"
                    style={{
                      background:
                        "radial-gradient(60% 80% at 50% 30%, rgba(108,140,255,.18), transparent 70%), linear-gradient(160deg, #10141d, #151b28)",
                    }}
                  >
                    <div className="absolute inset-0 flex items-center justify-center">
                      <PackageCheck className="text-slate-700 group-hover:text-accent/60 transition-colors" size={44} />
                    </div>
                    <span className="absolute top-3 right-3 text-[10.5px] px-2 py-0.5 rounded-full bg-emerald-400/10 text-emerald-300">
                      {tier}
                    </span>
                  </div>
                  <div className="p-5">
                    <div className="font-mono text-xs text-slate-400">{j.id.slice(0, 16)}</div>
                    <div className="text-slate-300 text-sm mt-1">{model}</div>
                    <div className="grid grid-cols-2 gap-x-4 gap-y-1 mt-4 text-xs">
                      {g?.triangles ? (
                        <div className="text-slate-500">
                          {t("三角面")} <span className="text-slate-300 font-mono">{(g.triangles / 1e6).toFixed(2)}M</span>
                        </div>
                      ) : null}
                      {g?.uvTriangles && g.triangles ? (
                        <div className="text-slate-500">
                          UV{" "}
                          <span className="text-emerald-300 font-mono">
                            {Math.round((g.uvTriangles / g.triangles) * 100)}%
                          </span>
                        </div>
                      ) : null}
                      {res?.inputImages ? (
                        <div className="text-slate-500">
                          {t("输入")} <span className="text-slate-300 font-mono">{res.inputImages} {t("图")}</span>
                        </div>
                      ) : null}
                      {comp?.componentCountAfter !== undefined ? (
                        <div className="text-slate-500">
                          {t("组件")} <span className="text-slate-300 font-mono">{comp.componentCountAfter}</span>
                        </div>
                      ) : null}
                    </div>
                    <div className="mt-4 flex gap-2">
                      <Link
                        to={`/studio?add=${j.id}`}
                        className="flex-1 text-center text-xs py-2 rounded-lg accent-gradient text-white font-semibold hover:brightness-110 transition"
                      >
                        {t("在工作台打开")}
                      </Link>
                      <a
                        href={`/#/embed/${j.id}`}
                        target="_blank"
                        rel="noreferrer"
                        className="text-center text-xs py-2 px-3 rounded-lg border border-white/15 text-slate-300 hover:bg-white/5 transition"
                        title={t("在新标签打开只读嵌入视图")}
                      >
                        {t("只读视图")}
                      </a>
                    </div>
                  </div>
                </div>
              );
            })}
          </div>
        )}
      </div>
      <Footer />
    </div>
  );
}
