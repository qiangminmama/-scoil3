import { useEffect, useState, type FormEvent } from "react";
import { Link } from "react-router-dom";
import Nav from "../components/Nav";

type MapWorld = {
  id: string;
  title: string;
  kind: string;
  created_at: string;
  horizontal_m: [number, number];
  feature_counts: { buildings: number; roads: number; trails: number; water: number };
  building_height_sources: { height: number; levels: number; estimated: number };
};

const EXAMPLE = { name: "Yosemite Valley", west: "-119.601", south: "37.738", east: "-119.580", north: "37.752" };
const BOUNDS = [
  ["west", "西侧经度"], ["south", "南侧纬度"], ["east", "东侧经度"], ["north", "北侧纬度"],
] as const;
const field = "w-full rounded-lg border border-white/15 bg-slate-950 p-2.5 text-sm text-slate-100";

export default function MapWorldPage() {
  const [area, setArea] = useState(EXAMPLE);
  const [worlds, setWorlds] = useState<MapWorld[]>([]);
  const [offline, setOffline] = useState(false);
  const [osm, setOsm] = useState<File>();
  const [dem, setDem] = useState<File>();
  const [aerial, setAerial] = useState(false);
  const [imagery, setImagery] = useState<File>();
  const [pending, setPending] = useState(false);
  const [error, setError] = useState("");
  const [listError, setListError] = useState("");

  useEffect(() => {
    const controller = new AbortController();
    fetch("/api/local-worlds", { signal: controller.signal })
      .then(async (response) => {
        if (!response.ok) throw new Error("无法读取已生成的模型");
        const list: MapWorld[] = await response.json();
        const maps = list.filter((item) => item.kind === "map-mesh");
        maps.sort((a, b) => b.created_at.localeCompare(a.created_at));
        setWorlds((current) => [...current, ...maps.filter((item) => !current.some((world) => world.id === item.id))]);
      })
      .catch(() => {
        if (!controller.signal.aborted) setListError("无法读取已生成的模型");
      });
    return () => controller.abort();
  }, []);

  async function generate(event: FormEvent<HTMLFormElement>) {
    event.preventDefault();
    if (pending) return;
    setPending(true);
    setError("");
    const payload = JSON.stringify({
      name: area.name.trim(), west: Number(area.west), south: Number(area.south),
      east: Number(area.east), north: Number(area.north),
      aerial_imagery: !offline && aerial,
    });
    try {
      const files = new FormData();
      if (offline && osm && dem) {
        files.append("area_json", payload);
        files.append("osm", osm);
        files.append("dem", dem);
        if (imagery) files.append("imagery", imagery);
      }
      const response = await fetch(offline ? "/api/map-worlds/import" : "/api/map-worlds", {
        method: "POST",
        ...(offline ? { body: files } : { headers: { "Content-Type": "application/json" }, body: payload }),
      });
      const result = await response.json();
      if (!response.ok) {
        const detail = result.detail;
        throw new Error(typeof detail === "string" ? detail : detail?.[0]?.msg || "地图建模失败");
      }
      setWorlds((current) => [result, ...current.filter((world) => world.id !== result.id)]);
    } catch (cause) {
      setError(cause instanceof Error ? cause.message : "地图建模失败");
    } finally {
      setPending(false);
    }
  }

  return (
    <div className="min-h-screen bg-[#0b0e14] text-slate-100">
      <Nav />
      <main className="mx-auto max-w-6xl px-6 pb-16 pt-24">
        <h1 className="text-3xl font-semibold tracking-tight">地图生成 3D 模型</h1>
        <p className="mt-3 max-w-2xl text-sm leading-6 text-slate-400">
          指定景区的 WGS84 范围，从地形高程与地图要素生成可预览、可下载的 GLB。
        </p>
        <div className="mt-8 grid items-start gap-7 lg:grid-cols-[360px_1fr]">
          <form onSubmit={generate} className="space-y-4 rounded-xl border border-white/10 bg-white/[0.025] p-5">
            <label className="block space-y-1.5 text-sm">
              <span>景区名称</span>
              <input className={field} value={area.name} maxLength={100} required
                onChange={(event) => setArea({ ...area, name: event.target.value })} />
            </label>
            <div className="grid grid-cols-2 gap-3">
              {BOUNDS.map(([key, label]) => (
                <label className="space-y-1.5 text-sm" key={key}>
                  <span>{label}（°）</span>
                  <input className={field} type="number" step="any" required value={area[key]}
                    onChange={(event) => setArea({ ...area, [key]: event.target.value })} />
                </label>
              ))}
            </div>
            <p className="text-xs leading-5 text-slate-400">每边 100 米至 4 公里。在线模式使用美国 USGS 3DEP 覆盖范围。</p>
            <label className="flex items-center gap-2 text-sm">
              <input type="checkbox" checked={offline} onChange={(event) => setOffline(event.target.checked)} />
              导入已有源文件
            </label>
            {offline ? (
              <div className="space-y-3 text-sm text-slate-300">
                <label className="block space-y-1.5"><span>OSM 导出文件</span>
                  <input className={field} type="file" accept=".osm,.xml,.json" required onChange={(event) => setOsm(event.target.files?.[0])} />
                </label>
                <label className="block space-y-1.5"><span>同范围 USGS Float32 TIFF</span>
                  <input className={field} type="file" accept=".tif,.tiff" required onChange={(event) => setDem(event.target.files?.[0])} />
                </label>
                <label className="block space-y-1.5"><span>同范围 WGS84 RGB 正射 GeoTIFF（可选）</span>
                  <input className={field} type="file" accept=".tif,.tiff" onChange={(event) => setImagery(event.target.files?.[0])} />
                  <span className="block text-xs text-slate-400">请使用具有相应使用权的影像。</span>
                </label>
              </div>
            ) : (
              <label className="flex items-center gap-2 text-sm">
                <input type="checkbox" checked={aerial} onChange={(event) => setAerial(event.target.checked)} />
                加载 USGS / USDA 航拍地表影像
              </label>
            )}
            <button className="w-full rounded-lg accent-gradient px-4 py-2.5 text-sm font-semibold disabled:opacity-50" disabled={pending}>
              {pending ? "正在生成地形与网格…" : "生成 3D 模型"}
            </button>
            <div role="status" aria-live="polite" className="text-sm text-rose-300">{error}</div>
          </form>
          <section aria-label="已生成的模型" className="space-y-3">
            <h2 className="text-lg font-medium">已生成的模型</h2>
            {listError && <p className="text-sm text-rose-300">{listError}</p>}
            {!worlds.length && <p className="rounded-xl border border-white/10 p-5 text-sm text-slate-400">生成完成后，可以在这里预览和下载。</p>}
            {worlds.map((world) => (
              <article key={world.id} className="rounded-xl border border-white/10 bg-white/[0.025] p-5">
                <h3 className="font-medium">{world.title}</h3>
                <p className="mt-2 text-xs leading-5 text-slate-400">
                  {world.horizontal_m.map((value) => Math.round(value).toLocaleString()).join(" × ")} 米
                  {" · "}{world.feature_counts.buildings} 处建筑（{world.building_height_sources.estimated} 处使用默认高度）
                  {" · "}{world.feature_counts.roads} 段道路
                  {" · "}{world.feature_counts.trails} 段步道
                  {" · "}{world.feature_counts.water} 处水体要素
                </p>
                <div className="mt-4 flex flex-wrap gap-4 text-sm text-sky-300">
                  <Link to={`/worlds?w=${world.id}`}>预览 3D</Link>
                  <a href={`/api/local-worlds/${world.id}/files/map.glb`} download>GLB</a>
                  <a href={`/api/local-worlds/${world.id}/files/map-package.zip`} download>完整 ZIP（含来源与许可）</a>
                </div>
                <p className="mt-3 text-xs text-slate-400">
                  <a className="underline" href="https://www.openstreetmap.org/copyright">© OpenStreetMap contributors</a>
                  {" · "}<a className="underline" href="https://www.usgs.gov/3d-elevation-program">USGS 3DEP</a>
                </p>
              </article>
            ))}
          </section>
        </div>
      </main>
    </div>
  );
}
