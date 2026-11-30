/**
 * SceneLayout insurance layer. Everything that enters the system — LLM output,
 * presets, patches, old localStorage scenes — passes through sanitizeLayout so
 * the builder only ever sees a valid, id-stamped, idempotent layout. A drunk
 * LLM produces a corrected scene, never a crash.
 */

import {
  expandGrove,
  findWaterSpot,
  heightAt,
  inferStyle,
  normRot,
  WATER_LEVEL,
  type BldgSpot,
  type BuildingKind,
  type CameraPlan,
  type CameraShot,
  type GroveSpec,
  type PropKind,
  type RectSpot,
  type SceneLayout,
  type StylePreset,
  type TimeOfDay,
  type TreeKind,
} from "./scene";

export interface SanitizeResult {
  layout: SceneLayout;
  fixes: string[];
}

/* ---------- primitive guards ---------- */

const num = (v: unknown, def: number): number =>
  typeof v === "number" && Number.isFinite(v) ? v : def;
const hasNum = (v: unknown): v is number => typeof v === "number" && Number.isFinite(v);
const str = (v: unknown): string | undefined => (typeof v === "string" && v.trim() ? v.trim() : undefined);
const clamp = (v: number, lo: number, hi: number) => Math.min(hi, Math.max(lo, v));
const r2 = (v: number) => Math.round(v * 100) / 100;

const BUILDING_KINDS: BuildingKind[] = ["cottage", "pavilion", "windmill", "watermill", "tower"];
const TREE_KINDS: TreeKind[] = ["round", "bamboo", "pine"];
const PROP_KINDS: PropKind[] = ["lantern", "rock", "fence", "bridge", "tent", "stall", "banner", "logs", "stump", "fountain"];
const STYLES: StylePreset[] = ["gufeng", "pastoral", "forest", "snow", "jiangnan", "autumn"];
const TODS: TimeOfDay[] = ["dawn", "day", "dusk", "night"];

const DEFAULT_GROUND: Record<StylePreset, string> = {
  gufeng: "#9bc98a",
  pastoral: "#e8d9b5",
  forest: "#c8d6b8",
  snow: "#f0f4f8",
  jiangnan: "#c3d6a0",
  autumn: "#d6c48a",
};

const CAPS = { buildings: 12, trees: 260, props: 40, water: 4, paths: 6, groves: 8, models: 12 };

function pick<T extends string>(v: unknown, allowed: T[]): T | undefined {
  return allowed.includes(v as T) ? (v as T) : undefined;
}

function isHex(v: unknown): v is string {
  return typeof v === "string" && /^#[0-9a-fA-F]{6}$/.test(v);
}

/* ---------- structural fixes ---------- */

/** Push overlapping buildings apart until pairwise clearance (≤5 passes). */
function separateBuildings(bs: BldgSpot[], bound: number): boolean {
  let moved = false;
  for (let pass = 0; pass < 5; ++pass) {
    let any = false;
    for (let i = 0; i < bs.length; ++i) {
      for (let j = i + 1; j < bs.length; ++j) {
        const a = bs[i], b = bs[j];
        const dx = b.x - a.x, dz = b.z - a.z;
        const dist = Math.hypot(dx, dz) || 0.01;
        const min = 2.6 * ((a.scale ?? 1) + (b.scale ?? 1));
        if (dist >= min) continue;
        const push = (min - dist) / 2;
        const ux = dx / dist, uz = dz / dist;
        a.x = r2(clamp(a.x - ux * push, -bound, bound));
        a.z = r2(clamp(a.z - uz * push, -bound, bound));
        b.x = r2(clamp(b.x + ux * push, -bound, bound));
        b.z = r2(clamp(b.z + uz * push, -bound, bound));
        any = true;
        moved = true;
      }
    }
    if (!any) break;
  }
  return moved;
}

/** Keep water away from buildings and path centers — shrink once, then relocate. */
function resolveWater(waters: RectSpot[], buildings: BldgSpot[], paths: RectSpot[]): boolean {
  let moved = false;
  for (const w of waters) {
    const hitsBuilding = buildings.some(
      (b) => Math.hypot(w.x - b.x, w.z - b.z) < Math.max(w.w, w.d) / 2 + 2.6,
    );
    const hitsPath = paths.some((p) =>
      Math.abs(w.x - p.x) < w.w / 2 + p.w / 2 && Math.abs(w.z - p.z) < w.d / 2 + p.d / 2,
    );
    if (!hitsBuilding && !hitsPath) continue;
    w.w = r2(w.w * 0.75);
    w.d = r2(w.d * 0.75);
    const still = buildings.some(
      (b) => Math.hypot(w.x - b.x, w.z - b.z) < Math.max(w.w, w.d) / 2 + 2.6,
    );
    if (still || hitsPath) {
      const spot = findWaterSpot(
        { buildings, water: waters.filter((x) => x !== w), paths } as SceneLayout,
        w.w,
        w.d,
      );
      w.x = spot.x;
      w.z = spot.z;
    }
    moved = true;
  }
  return moved;
}

/** Stamp missing/duplicate ids: b1.., t1.., pa1.., w1.., p1.., m1.. */
function stampIds(layout: SceneLayout): number {
  let stamped = 0;
  const seen = new Set<string>();
  const stamp = (arr: { id?: string }[], prefix: string) => {
    let max = 0;
    for (const it of arr) {
      const m = it.id?.match(new RegExp(`^${prefix}(\\d+)$`));
      if (m) max = Math.max(max, parseInt(m[1], 10));
    }
    for (const it of arr) {
      if (!it.id || seen.has(it.id) || !new RegExp(`^${prefix}\\d+$`).test(it.id)) {
        max += 1;
        it.id = `${prefix}${max}`;
        stamped += 1;
      }
      seen.add(it.id);
    }
  };
  stamp(layout.buildings, "b");
  stamp(layout.paths ?? [], "pa");
  stamp(layout.water ?? [], "w");
  stamp(layout.props ?? [], "p");
  stamp(layout.trees, "t");
  stamp(layout.models ?? [], "m");
  return stamped;
}

/** Gentle default dolly: 3 shots sweeping the front hemisphere around the focal object. */
export function defaultCameraPlan(layout: SceneLayout): CameraPlan {
  let cx = 0, cz = 0;
  if (layout.buildings.length) {
    cx = layout.buildings[0].x;
    cz = layout.buildings[0].z;
  } else if (layout.water?.length) {
    cx = layout.water[0].x;
    cz = layout.water[0].z;
  }
  const size = layout.terrain?.size ?? 40;
  const radius = size * 0.55;
  const h = Math.max(4, size * 0.3);
  const shot = (deg: number): CameraShot => {
    const rad = (deg * Math.PI) / 180;
    return {
      pos: [r2(cx + Math.cos(rad) * radius), r2(h), r2(cz + Math.sin(rad) * radius)],
      look: [r2(cx), 1.4, r2(cz)],
      dur: 7,
    };
  };
  return { shots: [shot(35), shot(90), shot(145)], loop: true };
}

function sanitizeCamera(raw: unknown, layout: SceneLayout): { plan: CameraPlan; fixed: boolean } {
  const c = raw as { shots?: unknown; loop?: unknown } | undefined;
  if (c && Array.isArray(c.shots) && c.shots.length) {
    const toVec = (arr: unknown, minY = -60): [number, number, number] | null => {
      if (!Array.isArray(arr) || arr.length < 3) return null;
      const v = arr.slice(0, 3);
      if (!v.every(hasNum)) return null;
      const out = v.map((x) => r2(clamp(x as number, -60, 60))) as [number, number, number];
      out[1] = r2(clamp(out[1], Math.max(0.5, minY), 60));
      return out;
    };
    const shots: CameraShot[] = [];
    for (const s of c.shots.slice(0, 8)) {
      const so = s as { pos?: unknown; look?: unknown; dur?: unknown };
      const pos = toVec(so.pos, 0.5);
      const look = toVec(so.look);
      if (!pos || !look) continue;
      shots.push({ pos, look, dur: r2(clamp(num(so.dur, 6), 2, 20)) });
    }
    if (shots.length >= 2) return { plan: { shots, loop: c.loop === true }, fixed: shots.length < c.shots.length };
  }
  return { plan: defaultCameraPlan(layout), fixed: !!c };
}

/* ---------- main entry ---------- */

export function sanitizeLayout(raw: unknown): SanitizeResult {
  const fixes: string[] = [];
  if (!raw || typeof raw !== "object" || Array.isArray(raw)) {
    const empty: SceneLayout = {
      label: "空场景",
      style: "pastoral",
      groundColor: DEFAULT_GROUND.pastoral,
      buildings: [],
      trees: [],
    };
    empty.camera = defaultCameraPlan(empty);
    return { layout: empty, fixes: ["布局数据无效,已回退为空场景"] };
  }
  const src = raw as Record<string, unknown>;
  const layout: SceneLayout = { groundColor: "", buildings: [], trees: [] };

  // label / style / groundColor / time / fog
  const label = str(src.label);
  if (label) layout.label = label.slice(0, 40);
  let style = pick(src.style, STYLES);
  if (src.style !== undefined && !style) fixes.push(`未知风格 ${String(src.style)} 已忽略`);
  layout.groundColor = isHex(src.groundColor)
    ? (src.groundColor as string).toLowerCase()
    : "";
  if (!layout.groundColor) {
    if (src.groundColor !== undefined) fixes.push("地面颜色无效,已用风格默认色");
    layout.groundColor = DEFAULT_GROUND[style ?? "pastoral"];
  }
  if (!style) {
    style = inferStyle({ ...layout, style: undefined } as SceneLayout);
    if (src.groundColor !== undefined) fixes.push(`已按地面色推断风格:${style}`);
  }
  layout.style = style;
  const tod = pick(src.timeOfDay, TODS);
  layout.timeOfDay = tod ?? "day";
  if (src.timeOfDay !== undefined && !tod) fixes.push("时间无效,已用白天");
  layout.fog = r2(clamp(num(src.fog, 0.15), 0, 0.9));

  // terrain
  const t = (src.terrain ?? {}) as Record<string, unknown>;
  const size = Math.round(clamp(num(t.size, 40), 20, 64));
  const hills = r2(clamp(num(t.hills, 0.3), 0, 1.3));
  const rough = r2(clamp(num(t.roughness, 0.3), 0, 1));
  layout.terrain = { size, hills, roughness: rough };
  const bound = size / 2 - 2.5;

  // buildings
  const bRaw = Array.isArray(src.buildings) ? src.buildings : [];
  let dropped = 0;
  for (const b of bRaw) {
    if (layout.buildings.length >= CAPS.buildings) { dropped += bRaw.length - layout.buildings.length; break; }
    const bo = b as Record<string, unknown>;
    if (!hasNum(bo.x) || !hasNum(bo.z)) { dropped++; continue; }
    layout.buildings.push({
      kind: pick(bo.kind, BUILDING_KINDS) ?? "cottage",
      x: r2(clamp(bo.x, -bound, bound)),
      z: r2(clamp(bo.z, -bound, bound)),
      rot: normRot(num(bo.rot, 0)),
      scale: r2(clamp(num(bo.scale, 1), 0.4, 3)),
    });
  }
  if (dropped > 0) fixes.push(`忽略 ${dropped} 个无效/超量建筑`);
  if (separateBuildings(layout.buildings, bound)) fixes.push("已拉开过近的建筑");

  // paths & water (order matters: water resolves against paths)
  const pRaw = Array.isArray(src.paths) ? src.paths : [];
  layout.paths = [];
  for (const p of pRaw.slice(0, CAPS.paths)) {
    const po = p as Record<string, unknown>;
    if (!hasNum(po.x) || !hasNum(po.z)) continue;
    layout.paths.push({
      x: r2(clamp(po.x, -bound, bound)),
      z: r2(clamp(po.z, -bound, bound)),
      w: r2(clamp(num(po.w, 1.6), 0.8, 20)),
      d: r2(clamp(num(po.d, 8), 0.8, 24)),
    });
  }
  const wRaw = Array.isArray(src.water) ? src.water : [];
  layout.water = [];
  for (const w of wRaw.slice(0, CAPS.water)) {
    const wo = w as Record<string, unknown>;
    if (!hasNum(wo.x) || !hasNum(wo.z)) continue;
    layout.water.push({
      x: r2(clamp(wo.x, -bound, bound)),
      z: r2(clamp(wo.z, -bound, bound)),
      w: r2(clamp(num(wo.w, 8), 2, 26)),
      d: r2(clamp(num(wo.d, 6), 2, 26)),
    });
  }
  if (resolveWater(layout.water, layout.buildings, layout.paths)) fixes.push("已挪开压到建筑/道路的水面");

  // props
  const prRaw = Array.isArray(src.props) ? src.props : [];
  layout.props = [];
  for (const p of prRaw.slice(0, CAPS.props)) {
    const po = p as Record<string, unknown>;
    if (!hasNum(po.x) || !hasNum(po.z)) continue;
    layout.props.push({
      kind: pick(po.kind, PROP_KINDS) ?? "rock",
      x: r2(clamp(po.x, -bound, bound)),
      z: r2(clamp(po.z, -bound, bound)),
      scale: r2(clamp(num(po.scale, 1), 0.3, 3)),
    });
  }

  // trees: explicit spots first, then groves expand into the remaining budget
  layout.trees = [];
  const trRaw = Array.isArray(src.trees) ? src.trees : [];
  for (const t of trRaw) {
    if (layout.trees.length >= CAPS.trees) break;
    const to = t as Record<string, unknown>;
    if (!hasNum(to.x) || !hasNum(to.z)) continue;
    layout.trees.push({
      kind: pick(to.kind, TREE_KINDS) ?? "round",
      x: r2(clamp(to.x, -bound, bound)),
      z: r2(clamp(to.z, -bound, bound)),
      scale: r2(clamp(num(to.scale, 1), 0.4, 2.5)),
    });
  }
  const gRaw = Array.isArray(src.groves) ? src.groves : [];
  let groveCount = 0;
  for (const g of gRaw.slice(0, CAPS.groves)) {
    const go = g as Record<string, unknown>;
    if (!hasNum(go.cx) || !hasNum(go.cz)) continue;
    const grove: GroveSpec = {
      kind: pick(go.kind, TREE_KINDS) ?? "round",
      cx: r2(clamp(go.cx, -bound, bound)),
      cz: r2(clamp(go.cz, -bound, bound)),
      radius: r2(clamp(num(go.radius, 4), 1.5, 14)),
      count: Math.round(clamp(num(go.count, 12), 2, 60)),
      scale: r2(clamp(num(go.scale, 1), 0.4, 2)),
    };
    const budget = CAPS.trees - layout.trees.length;
    if (budget <= 0) { fixes.push("树达到上限,部分树丛未展开"); break; }
    const grown = grove.count > budget ? { ...grove, count: budget } : grove;
    if (grown.count < grove.count) fixes.push("树达到上限,树丛被截断");
    layout.trees.push(...expandGrove(layout as SceneLayout, grown));
    groveCount++;
  }
  // groves are authoring sugar only — never persisted, keeps sanitize idempotent

  // models
  const mRaw = Array.isArray(src.models) ? src.models : [];
  layout.models = [];
  for (const m of mRaw.slice(0, CAPS.models)) {
    const mo = m as Record<string, unknown>;
    const jobId = str(mo.jobId);
    if (!jobId) continue;
    layout.models.push({
      jobId,
      x: r2(clamp(num(mo.x, 0), -bound, bound)),
      z: r2(clamp(num(mo.z, 0), -bound, bound)),
      rot: normRot(num(mo.rot, 0)),
      targetSize: r2(clamp(num(mo.targetSize, 3), 0.5, 12)),
    });
  }

  // ids & camera
  const stamped = stampIds(layout);
  if (stamped > 0) fixes.push(`补齐 ${stamped} 个对象编号`);
  const cam = sanitizeCamera(src.camera, layout as SceneLayout);
  layout.camera = cam.plan;
  if (cam.fixed) fixes.push("运镜数据无效,已生成默认环绕运镜");

  // sanity: every building must sit above the water line (not in a carved basin)
  for (const b of layout.buildings) {
    if (heightAt(layout as SceneLayout, b.x, b.z) < WATER_LEVEL - 0.05) {
      const spot = findWaterSpot(layout as SceneLayout, 8, 6);
      b.x = spot.x;
      b.z = spot.z;
      fixes.push("建筑落进了水里,已挪到岸边");
      break;
    }
  }

  return { layout, fixes };
}
