import * as THREE from "three";
import type { Placement } from "./pages/Studio";
import { layoutFor, matchStyle, SCENE_INTENT_RE } from "./builders/presets";
import {
  applyObjectOp,
  patchLayout,
  type LayoutPatch,
  type SceneLayout,
  type StylePreset,
} from "./builders/scene";
import { sanitizeLayout } from "./builders/sanitize";

/* ================= operation schema ================= */

export type AgentOp =
  | { op: "spawn_layout"; preset: StylePreset; scale?: number }
  | { op: "layout_set"; layout: unknown } // LLM-authored full scene — sanitized on execute
  | { op: "layout_update"; patch?: LayoutPatch; replace?: SceneLayout }
  | { op: "object_add"; type: "building" | "tree" | "prop" | "water" | "path" | "model"; spec: Record<string, unknown> }
  | { op: "object_move"; id: string; x?: number; z?: number }
  | { op: "object_remove"; id: string }
  | { op: "add"; primitive: "cube" | "sphere" | "cylinder" | "cone" | "torus"; color?: string; position?: [number, number, number]; scale?: number }
  | { op: "remove"; target: "selected" | "last" | "all" }
  | { op: "transform"; target: "selected" | "last" | "all"; position?: [number, number, number]; offset?: [number, number, number]; rotateDeg?: [number, number, number]; scale?: number }
  | { op: "material"; target: "selected" | "last" | "all"; color?: string; roughness?: number; metalness?: number; mode?: "original" | "clay" | "wireframe" }
  | { op: "light"; intensity?: number; color?: string }
  | { op: "ambient"; intensity?: number }
  | { op: "exposure"; value: number };

export interface AgentPlan {
  ops: AgentOp[];
  reply: string;
  source: "llm" | "rules";
}

/* ================= color dictionary ================= */

const COLORS: Record<string, string> = {
  "红": "#ff4d4f", "红色": "#ff4d4f", "red": "#ff4d4f",
  "蓝": "#4d7cff", "蓝色": "#4d7cff", "blue": "#4d7cff",
  "绿": "#3ddc97", "绿色": "#3ddc97", "green": "#3ddc97",
  "黄": "#ffd666", "黄色": "#ffd666", "yellow": "#ffd666",
  "橙": "#ff9c4d", "橙色": "#ff9c4d", "orange": "#ff9c4d",
  "紫": "#b06cff", "紫色": "#b06cff", "purple": "#b06cff",
  "粉": "#ff7ab8", "粉色": "#ff7ab8", "pink": "#ff7ab8",
  "白": "#f2f4f8", "白色": "#f2f4f8", "white": "#f2f4f8",
  "黑": "#1c1f26", "黑色": "#1c1f26", "black": "#1c1f26",
  "灰": "#9aa3b5", "灰色": "#9aa3b5", "gray": "#9aa3b5", "grey": "#9aa3b5",
  "金": "#d4af37", "金色": "#d4af37", "gold": "#d4af37",
  "银": "#c9d1dd", "银色": "#c9d1dd", "silver": "#c9d1dd",
};

/* ================= rule-based fallback parser ================= */

export function normalizeColor(c?: string): string | undefined {
  if (!c) return undefined;
  if (c.startsWith("#") || /^[a-zA-Z]+$/.test(c)) return COLORS[c.toLowerCase()] ?? c;
  return COLORS[c] ?? undefined;
}

function findColor(text: string): string | undefined {
  const lower = text.toLowerCase();
  for (const [k, v] of Object.entries(COLORS)) {
    if (lower.includes(k)) return v;
  }
  return undefined;
}

function findNum(text: string): number | undefined {
  const m = text.match(/(-?\d+(?:\.\d+)?)/);
  return m ? parseFloat(m[1]) : undefined;
}

export function ruleParse(prompt: string, placements: Placement[]): AgentPlan {
  const text = prompt.toLowerCase();
  const ops: AgentOp[] = [];
  const notes: string[] = [];
  const color = findColor(prompt);
  const hasScene = placements.some((p) => p.layout);

  // style presets: full procedural scenes — swap the whole layout if one exists
  const style = matchStyle(text);
  if (style && (SCENE_INTENT_RE.test(text) || !hasScene)) {
    if (hasScene) {
      ops.push({ op: "layout_update", replace: layoutFor(style) });
      return { ops, reply: `已切换为${layoutFor(style).label ?? style}风格(地形+植被+氛围整体更新)。`, source: "rules" };
    }
    ops.push({ op: "spawn_layout", preset: style });
    return { ops, reply: `已生成 ${layoutFor(style).label ?? style}(地形+建筑+植被+道具),可继续用提示词调整。`, source: "rules" };
  }

  /* scene layout adjustments: terrain / time / fog / water / trees / ground */
  let groundPatched = false;
  if (/丘陵|起伏|山地|山坡|高低/.test(text)) {
    const h = /更|再|特别|非常|陡/.test(text) ? 1.15 : 0.85;
    ops.push({ op: "layout_update", patch: { hills: h, roughness: 0.5 } });
    notes.push("地形起伏");
  } else if (/平坦|平原|平地|不想要山|不要山/.test(text)) {
    ops.push({ op: "layout_update", patch: { hills: 0.06, roughness: 0.15 } });
    notes.push("地形平坦");
  }
  let tod: "dawn" | "day" | "dusk" | "night" | null = null;
  if (/黄昏|日落|夕阳|傍晚/.test(text)) tod = "dusk";
  else if (/清晨|黎明|日出|拂晓|晨光/.test(text)) tod = "dawn";
  else if (/夜晚|夜里|晚上|夜色|星空|黑夜/.test(text)) tod = "night";
  else if (/正午|白天/.test(text)) tod = "day";
  if (tod) {
    ops.push({ op: "layout_update", patch: { timeOfDay: tod } });
    notes.push(tod === "dusk" ? "黄昏" : tod === "dawn" ? "清晨" : tod === "night" ? "夜晚" : "白天");
  }
  if (/浓雾/.test(text)) {
    ops.push({ op: "layout_update", patch: { fog: 0.75 } });
    notes.push("浓雾");
  } else if (/雾/.test(text)) {
    const clearFog = /无雾|雾散|雾消|去雾|关雾|没有雾/.test(text);
    ops.push({ op: "layout_update", patch: { fog: clearFog ? 0 : 0.45 } });
    notes.push(clearFog ? "雾散" : "薄雾");
  }
  const waterWord = /湖|水塘|池塘|水池|河流|河|溪|pond|lake|river/.test(text);
  if (waterWord && /去掉|移除|删除|没有/.test(text)) {
    ops.push({ op: "layout_update", patch: { water: { action: "remove" } } });
    notes.push("移除水面");
  } else if (waterWord && /(大一点|更大|大些|宽一点|加宽)/.test(text)) {
    ops.push({ op: "layout_update", patch: { water: { action: "bigger" } } });
    notes.push("水面扩大");
  } else if (waterWord && /(小一点|更小|小些|变窄)/.test(text)) {
    ops.push({ op: "layout_update", patch: { water: { action: "smaller" } } });
    notes.push("水面缩小");
  } else if (waterWord && /加|要|来|添|一片|个|block|新增/.test(text)) {
    const big = /大/.test(text), small = /小/.test(text);
    const river = /河|溪/.test(text);
    ops.push({
      op: "layout_update",
      patch: {
        water: {
          action: "add",
          w: river ? 3.5 : big ? 11 : small ? 4.5 : 8,
          d: river ? 12 : big ? 8 : small ? 3.5 : 6,
        },
      },
    });
    notes.push(river ? "新增河流" : "新增水面");
  }
  if (/树/.test(text) && /(多|密|茂密|绿化|多种)/.test(text)) {
    ops.push({ op: "layout_update", patch: { treeDensity: 1.7 } });
    notes.push("树木更密");
  } else if (/树/.test(text) && /(少|稀|砍)/.test(text)) {
    ops.push({ op: "layout_update", patch: { treeDensity: 0.4 } });
    notes.push("树木稀疏");
  }
  if (/草地|草坪/.test(text)) {
    ops.push({ op: "layout_update", patch: { groundColor: "#9bc98a" } });
    notes.push("草地");
    groundPatched = true;
  } else if (/麦田|秋天|金黄的地|稻田/.test(text)) {
    ops.push({ op: "layout_update", patch: { groundColor: "#d9b95a" } });
    notes.push("金色大地");
    groundPatched = true;
  } else if (/地面|地皮|土地/.test(text) && color) {
    ops.push({ op: "layout_update", patch: { groundColor: color } });
    notes.push("地面颜色");
    groundPatched = true;
  }
  // a layout tweak on an empty canvas: bootstrap a default scene first
  const hasLayoutOp = ops.some((o) => o.op === "layout_update");
  if (hasLayoutOp && !hasScene) {
    ops.unshift({ op: "spawn_layout", preset: style ?? "pastoral" });
  }
  const sceneTweaked = hasLayoutOp && hasScene;

  /* per-object adds inside the stylized scene (offline path; the LLM is better
   * at this when available) — supports counts and rough placement words */
  const activeLayout = [...placements].reverse().find((p) => p.layout)?.layout;
  const wantAdd = /加|来一个|来一|放一|摆|新增|add/.test(text);
  if (activeLayout && wantAdd) {
    const n = Math.min(parseInt(text.match(/(\d+)\s*[棵座盏块个根支]/)?.[1] ?? "1", 10) || 1, 8);
    const spotFor = (i: number): { x: number; z: number } => {
      const w = activeLayout.water?.[0];
      if (w && /湖边|池塘边|水边|河边|溪边/.test(text)) {
        const ang = 0.7 + i * 0.55;
        return { x: w.x + Math.cos(ang) * (w.w / 2 + 1.8), z: w.z + Math.sin(ang) * (w.d / 2 + 1.8) };
      }
      let x = 0, z = -7;
      if (/左|西|left/.test(text)) { x = -6; z = 0; }
      else if (/右|东|right/.test(text)) { x = 6; z = 0; }
      else if (/后|北/.test(text)) { z = -7; }
      else if (/前|南/.test(text)) { z = 6; }
      return { x: x + ((i % 3) - 1) * 2.6, z: z + Math.floor(i / 3) * 2.6 };
    };
    const adds: AgentOp[] = [];
    if (/小屋|茅屋|农舍|房子|cottage/.test(text)) {
      for (let i = 0; i < n; ++i) adds.push({ op: "object_add", type: "building", spec: { kind: "cottage", ...spotFor(i) } });
      notes.push(`加${n}座小屋`);
    } else if (/塔|tower/.test(text)) {
      // towers are tall landmarks — cap at 2 so a misparsed count can't spam them
      const k = Math.min(n, 2);
      for (let i = 0; i < k; ++i) adds.push({ op: "object_add", type: "building", spec: { kind: "tower", ...spotFor(i) } });
      notes.push(`加${k}座石塔`);
    } else if (/亭|阁|pavilion/.test(text)) {
      for (let i = 0; i < n; ++i) adds.push({ op: "object_add", type: "building", spec: { kind: "pavilion", ...spotFor(i) } });
      notes.push(`加${n}座凉亭`);
    } else if (/灯笼|lantern/.test(text)) {
      for (let i = 0; i < n; ++i) adds.push({ op: "object_add", type: "prop", spec: { kind: "lantern", ...spotFor(i) } });
      notes.push(`加${n}盏灯笼`);
    } else if (/篱笆|栅栏|fence/.test(text)) {
      adds.push({ op: "object_add", type: "prop", spec: { kind: "fence", ...spotFor(0) } });
      notes.push("加篱笆");
    } else if (/桥|bridge/.test(text)) {
      adds.push({ op: "object_add", type: "prop", spec: { kind: "bridge", ...spotFor(0) } });
      notes.push("加木桥");
    } else if (/石头|岩石|rock/.test(text)) {
      for (let i = 0; i < n; ++i) adds.push({ op: "object_add", type: "prop", spec: { kind: "rock", ...spotFor(i) } });
      notes.push(`加${n}块石头`);
    } else if (/树|竹|松/.test(text) && !hasLayoutOp) {
      const kind = /竹/.test(text) ? "bamboo" : /松|柏/.test(text) ? "pine" : "round";
      for (let i = 0; i < Math.max(n, 2); ++i) {
        const s = spotFor(i);
        adds.push({ op: "object_add", type: "tree", spec: { kind, x: s.x + (i % 2) * 1.4, z: s.z + Math.floor(i / 2) * 1.4 } });
      }
      notes.push(`加${kind === "bamboo" ? "竹" : kind === "pine" ? "松" : ""}树`);
    }
    ops.push(...adds);
  }

  // primitives
  const primDefs: [string[], "cube" | "sphere" | "cylinder" | "cone" | "torus"][] = [
    [["立方体", "方块", "cube", "box"], "cube"],
    [["球", "sphere"], "sphere"],
    [["圆柱", "cylinder"], "cylinder"],
    [["圆锥", "cone"], "cone"],
    [["圆环", "torus", "甜甜圈", "donut"], "torus"],
  ];
  for (const [words, prim] of primDefs) {
    if (words.some((w) => text.includes(w))) {
      const n = text.match(/(\d+)\s*个/);
      const count = n ? Math.min(parseInt(n[1]), 8) : 1;
      for (let i = 0; i < count; ++i) {
        ops.push({
          op: "add",
          primitive: prim,
          color,
          position: [i * 1.4 - (count - 1) * 0.7, 0.6, 0],
        });
      }
      notes.push(`add ${count}× ${prim}`);
    }
  }

  // remove — but don't also delete a placement when a layout tweak already
  // handles the request (e.g. "去掉湖" should not remove the whole scene)
  if (/删除|移除|去掉|清空|remove|delete|clear/.test(text) && !hasLayoutOp) {
    if (/全部|所有|所有对象|all|scene/.test(text)) ops.push({ op: "remove", target: "all" });
    else ops.push({ op: "remove", target: "last" });
    notes.push("remove");
  }

  // transform: position keywords
  if (/放到|移动|移到|放在|position|move/.test(text) && !/灯光|光源/.test(text)) {
    let offset: [number, number, number] | undefined;
    if (/左边|左侧|left/.test(text)) offset = [-3, 0, 0];
    else if (/右边|右侧|right/.test(text)) offset = [3, 0, 0];
    else if (/上面|上方|升高|up/.test(text)) offset = [0, 2, 0];
    else if (/下面|下方|降低|down/.test(text)) offset = [0, -2, 0];
    else if (/前面|前方|forward/.test(text)) offset = [0, 0, 3];
    else if (/后面|后方|back/.test(text)) offset = [0, 0, -3];
    else if (/中间|中心|center/.test(text)) offset = [-999, 0, 0]; // special: snap-to-center marker
    const num = findNum(text);
    if (offset && offset[0] === -999) {
      ops.push({ op: "transform", target: "last", position: [0, 0, 0] });
      notes.push("center");
    } else if (offset) {
      ops.push({ op: "transform", target: "last", offset });
      notes.push("move by offset");
    } else if (num !== undefined && /x|米|单位|units?/.test(text)) {
      // "右移 2 个单位" style
      const dir: [number, number, number] =
        /左|left/.test(text) ? [-num, 0, 0] :
        /上|up/.test(text) ? [0, num, 0] :
        /下|down/.test(text) ? [0, -num, 0] :
        /后|back/.test(text) ? [0, 0, -num] : [num, 0, 0];
      ops.push({ op: "transform", target: "last", offset: dir });
      notes.push("move by units");
    }
  }

  // rotate
  if (/旋转|rotate|转/.test(text)) {
    const deg = findNum(text) ?? 90;
    const axis: [number, number, number] =
      /x/i.test(text) && !/y|z/i.test(text.replace(/x/gi, "")) ? [deg, 0, 0] :
      /y/i.test(text) ? [0, deg, 0] :
      /z/i.test(text) ? [0, 0, deg] : [0, deg, 0];
    ops.push({ op: "transform", target: "last", rotateDeg: axis });
    notes.push(`rotate ${deg}°`);
  }

  // scale
  if (/放大|缩小|放大到|缩放|scale|放大倍/.test(text)) {
    let s = findNum(text);
    if (/放大两倍|两倍|double/.test(text)) s = 2;
    if (/缩小一半|一半|half/.test(text)) s = 0.5;
    if (s === undefined && /放大/.test(text)) s = 1.5;
    if (s === undefined && /缩小/.test(text)) s = 0.7;
    if (s !== undefined) {
      ops.push({ op: "transform", target: "last", scale: s });
      notes.push(`scale ${s}`);
    }
  }

  // material — global recolor only for non-scene placements; scene ground
  // color is handled by layout_update above
  if (color && !ops.some((o) => o.op === "add") && !groundPatched && !hasLayoutOp) {
    ops.push({ op: "material", target: "all", color });
    notes.push("set color");
  }
  if (/金属|metal/.test(text)) {
    ops.push({ op: "material", target: "all", metalness: 0.9, roughness: 0.25 });
    notes.push("metallic");
  }
  if (/粗糙|哑光|matte|rough/.test(text)) {
    ops.push({ op: "material", target: "all", roughness: 0.9, metalness: 0 });
    notes.push("rough");
  }
  if (/光滑|光亮|抛光|polish|glossy/.test(text)) {
    ops.push({ op: "material", target: "all", roughness: 0.15, metalness: 0.3 });
    notes.push("glossy");
  }
  if (/线框|wireframe/.test(text)) ops.push({ op: "material", target: "all", mode: "wireframe" });
  if (/素模|clay/.test(text)) ops.push({ op: "material", target: "all", mode: "clay" });
  if (/原材质|原本|original/.test(text)) ops.push({ op: "material", target: "all", mode: "original" });

  // light
  if (/灯|light/.test(text)) {
    if (/亮|bright|强|increase/.test(text)) ops.push({ op: "light", intensity: 4.5 });
    if (/暗|dim|弱|decrease/.test(text)) ops.push({ op: "light", intensity: 1.2 });
    const c = findColor(prompt);
    if (c) ops.push({ op: "light", color: c });
  }
  if (/曝光|exposure|亮度/.test(text)) {
    const v = findNum(text);
    if (v !== undefined) ops.push({ op: "exposure", value: v });
  }

  if (!ops.length) {
    return {
      ops: [],
      reply: "没有识别到可执行的指令。试试:生成一个森林场景 / 地形变成丘陵 / 改成黄昏 / 加点雾 / 加一个大湖 / 树多一点 / 草地 / 加一个红色立方体 / 放到左边 / 金属材质",
      source: "rules",
    };
  }
  if (sceneTweaked) {
    return { ops, reply: `已调整场景:${notes.join(", ")}。可继续追加描述。`, source: "rules" };
  }
  return { ops, reply: notes.join(" · "), source: "rules" };
}

/* ================= executor ================= */

export interface ExecState {
  placements: Placement[];
  setPlacements: (p: Placement[]) => void;
  selectedUid: string | null;
  setSelectedUid: (uid: string | null) => void;
  setMatMode: (m: "original" | "clay" | "wireframe") => void;
  setSunIntensity: (v: number) => void;
  setSunColor: (v: string) => void;
  setAmbIntensity: (v: number) => void;
  setExposure: (v: number) => void;
}

function resolveTargets(plan: AgentOp, placements: Placement[], selectedUid: string | null): Placement[] {
  const t = (plan as { target?: string }).target;
  if (t === "all") return placements;
  if (t === "selected" && selectedUid) {
    return placements.filter((p) => p.uid === selectedUid);
  }
  // last added
  return placements.length ? [placements[placements.length - 1]] : [];
}

export function executeOps(
  ops: AgentOp[],
  st: ExecState,
  toast: (s: string) => void,
): void {
  let cur = [...st.placements];
  const notes: string[] = [];
  let done = 0;
  for (const op of ops) {
    if (op.op === "add") {
      const uid = "prim:" + Math.random().toString(36).slice(2, 8);
      const n = cur.length;
      cur = [
        ...cur,
        {
          uid,
          primitive: op.primitive,
          color: normalizeColor(op.color),
          p: op.position ?? [n * 1.4, 0.6, 0],
          r: [0, 0, 0],
          s: op.scale ?? 1,
        },
      ];
      st.setPlacements(cur);
      done++;
    } else if (op.op === "remove") {
      if (op.target === "all") cur = [];
      else if (op.target === "selected" && st.selectedUid)
        cur = cur.filter((p) => p.uid !== st.selectedUid);
      else cur = cur.slice(0, -1);
      st.setPlacements(cur);
      done++;
    } else if (op.op === "transform") {
      const targets = resolveTargets(op, cur, st.selectedUid);
      cur = cur.map((pl) => {
        if (!targets.some((t) => t.uid === pl.uid)) return pl;
        let p = pl.p;
        if (op.position) {
          // snap-to-center marker used offset -999 in position
          if (op.position[0] === -999) p = [0, pl.p[1], pl.p[2]];
          else p = op.position;
        }
        if (op.offset) p = [pl.p[0] + op.offset[0], pl.p[1] + op.offset[1], pl.p[2] + op.offset[2]];
        let r = pl.r;
        if (op.rotateDeg) r = [pl.r[0] + THREE.MathUtils.degToRad(op.rotateDeg[0]), pl.r[1] + THREE.MathUtils.degToRad(op.rotateDeg[1]), pl.r[2] + THREE.MathUtils.degToRad(op.rotateDeg[2])];
        const s = op.scale !== undefined ? pl.s * op.scale : pl.s;
        return { ...pl, p, r, s };
      });
      st.setPlacements(cur);
      done++;
    } else if (op.op === "material") {
      if (op.mode) st.setMatMode(op.mode);
      // apply color/roughness/metalness to meshes via DOM bridge
      window.dispatchEvent(
        new CustomEvent("sf-agent-material", {
          detail: {
            target: op.target,
            color: normalizeColor(op.color),
            roughness: op.roughness,
            metalness: op.metalness,
            selectedUid: st.selectedUid,
          },
        }),
      );
      done++;
    } else if (op.op === "light") {
      if (op.intensity !== undefined) st.setSunIntensity(op.intensity);
      if (op.color !== undefined) st.setSunColor(op.color);
      done++;
    } else if (op.op === "ambient") {
      st.setAmbIntensity(op.intensity ?? 0.5);
      done++;
    } else if (op.op === "exposure") {
      st.setExposure(op.value);
      done++;
    } else if (op.op === "spawn_layout") {
      const uid = "scene-" + Math.random().toString(36).slice(2, 8);
      const layout = layoutFor(op.preset);
      // layout coords == world coords (p at origin) so camera plans line up
      cur = [...cur, {
        uid,
        layout,
        p: [0, 0, 0],
        r: [0, 0, 0],
        s: op.scale ?? 1,
      }];
      st.setPlacements(cur);
      // cinematic first impression: auto-frame the new scene
      window.dispatchEvent(new CustomEvent("sf-frame-scene"));
      done++;
    } else if (op.op === "layout_set") {
      // LLM-authored full scene — always through the sanitizer
      const { layout: clean, fixes } = sanitizeLayout(op.layout);
      const idx = cur.findIndex((pl) => pl.layout);
      if (idx >= 0) {
        cur = cur.map((pl, i) => (i === idx ? { ...pl, layout: clean } : pl));
      } else {
        cur = [...cur, {
          uid: "scene-" + Math.random().toString(36).slice(2, 8),
          layout: clean,
          p: [0, 0, 0],
          r: [0, 0, 0],
          s: 1,
        }];
      }
      st.setPlacements(cur);
      notes.push(...fixes);
      window.dispatchEvent(new CustomEvent("sf-frame-scene"));
      done++;
    } else if (op.op === "layout_update") {
      let changed = false;
      cur = cur.map((pl) => {
        if (!pl.layout) return pl;
        changed = true;
        if (op.replace) return { ...pl, layout: { ...op.replace } };
        return { ...pl, layout: patchLayout(pl.layout, op.patch ?? {}) };
      });
      if (changed) {
        st.setPlacements(cur);
        // a full style swap reshapes terrain + vegetation: re-frame
        if (op.replace) window.dispatchEvent(new CustomEvent("sf-frame-scene"));
      }
      if (changed) done++;
    } else if (op.op === "object_add" || op.op === "object_move" || op.op === "object_remove") {
      let idx = -1;
      for (let i = cur.length - 1; i >= 0; --i) {
        if (cur[i].layout) { idx = i; break; }
      }
      if (idx >= 0) {
        const next = applyObjectOp(cur[idx].layout as SceneLayout, op);
        if (next) {
          cur = cur.map((pl, i) => (i === idx ? { ...pl, layout: next } : pl));
          st.setPlacements(cur);
          done++;
        } else {
          notes.push(op.op === "object_move" || op.op === "object_remove"
            ? `对象 ${"id" in op ? op.id : ""} 不存在`
            : "对象参数无效,已忽略");
        }
      }
    }
  }
  st.setSelectedUid(null);
  const suffix = notes.length ? `(${notes.slice(0, 3).join(";")})` : "";
  toast(done ? `已执行 ${done} 项操作${suffix}` : `没有可执行的操作${suffix}`);
}

/* ================= LLM context: compact scene state ================= */

export interface ChatTurn {
  role: "user" | "assistant";
  content: string;
}

/** Human-readable summary of what was ACTUALLY executed. Small models
 * (Qwen-3B) often answer with echoes of earlier prompts, so the UI reports
 * the ops themselves instead of trusting the model's prose. */
export function describeOps(ops: AgentOp[]): string {
  const parts: string[] = [];
  let buildings = 0, trees = 0, water = 0, props = 0, models = 0, generic = 0;
  const moves: string[] = [];
  const dels: string[] = [];
  for (const o of ops) {
    switch (o.op) {
      case "layout_set": {
        const label = (o.layout as { label?: string } | null)?.label;
        parts.push("生成新场景" + (label ? `「${label}」` : ""));
        break;
      }
      case "spawn_layout":
        parts.push(`生成 ${o.preset} 预设场景`);
        break;
      case "object_add":
        if (o.type === "building") buildings++;
        else if (o.type === "tree") trees++;
        else if (o.type === "water") water++;
        else if (o.type === "model") models++;
        else props++;
        break;
      case "object_move":
        moves.push(o.id);
        break;
      case "object_remove":
        dels.push(o.id);
        break;
      case "layout_update": {
        if (o.replace) parts.push("整体替换场景");
        else {
          const keys = Object.keys(o.patch ?? {});
          if (keys.length) parts.push("调整:" + keys.join("+"));
        }
        break;
      }
      default:
        generic++;
    }
  }
  const adds: string[] = [];
  if (buildings) adds.push(`建筑×${buildings}`);
  if (trees) adds.push(`树×${trees}`);
  if (water) adds.push(`水面×${water}`);
  if (props) adds.push(`道具×${props}`);
  if (models) adds.push(`模型×${models}`);
  if (adds.length) parts.push("新增 " + adds.join("、"));
  if (moves.length) parts.push("移动 " + moves.join(","));
  if (dels.length) parts.push("删除 " + dels.join(","));
  if (generic) parts.push(`其他操作×${generic}`);
  return parts.join(" · ") || "无实际改动";
}

/** Compact scene state for the LLM: active layout with object ids (so edits can
 *  address b2/t17/...), capped tree list, asset catalog filled in by Studio. */
export function sceneSummary(placements: Placement[]): Record<string, unknown> {
  const pl = [...placements].reverse().find((p) => p.layout);
  const others = placements.filter((p) => !p.layout).length;
  if (!pl?.layout) return { scene: null, otherObjects: others };
  const l = pl.layout;
  const trees = l.trees.slice(0, 80).map((t) => ({ id: t.id, kind: t.kind, x: t.x, z: t.z }));
  return {
    label: l.label ?? null,
    style: l.style ?? null,
    timeOfDay: l.timeOfDay ?? "day",
    fog: l.fog ?? 0,
    terrain: l.terrain ?? {},
    buildings: l.buildings.map((b) => ({ id: b.id, kind: b.kind, x: b.x, z: b.z, scale: b.scale ?? 1 })),
    water: (l.water ?? []).map((w) => ({ id: w.id, x: w.x, z: w.z, w: w.w, d: w.d })),
    paths: (l.paths ?? []).map((p) => ({ id: p.id, x: p.x, z: p.z, w: p.w, d: p.d })),
    props: (l.props ?? []).map((p) => ({ id: p.id, kind: p.kind, x: p.x, z: p.z })),
    trees,
    treesOmitted: Math.max(0, l.trees.length - trees.length),
    models: (l.models ?? []).map((m) => ({ id: m.id, jobId: m.jobId, x: m.x, z: m.z })),
    otherObjects: others,
  };
}
