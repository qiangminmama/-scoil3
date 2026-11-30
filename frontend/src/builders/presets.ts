import { sanitizeLayout } from "./sanitize";
import type { SceneLayout, StylePreset } from "./scene";

export type { StylePreset };

/**
 * Style presets. The rule parser matches style keywords and returns one of
 * these; the LLM path can also emit layout JSON with the same shape. Presets
 * are authored with groves (clusters) instead of long tree coordinate lists —
 * sanitizeLayout expands them, stamps ids and adds a default camera plan.
 */

const STYLE_MATCHERS: [RegExp, StylePreset][] = [
  [/古风|中式|宫殿|庙宇|庭院|古建筑|中式建筑/, "gufeng"],
  [/田园|乡村|农场|牧歌|茅屋|pastoral|countryside/, "pastoral"],
  [/森林|树林|密林|forest|woods/, "forest"],
  [/雪|冬天|冬景|snow|winter/, "snow"],
  [/江南|水乡|水镇|古镇|河道|小桥流水|water ?town|canal/, "jiangnan"],
  [/秋|枫|红叶|银杏|金黄|autumn/, "autumn"],
];

/** Single source of style keyword matching (agent rules reuse this). */
export function matchStyle(prompt: string): StylePreset | null {
  const text = prompt.toLowerCase();
  for (const [re, preset] of STYLE_MATCHERS) {
    if (re.test(text)) return preset;
  }
  return null;
}

/** Prompt words that signal "build me a scene" rather than a passing mention. */
export const SCENE_INTENT_RE = /场景|布局|生成|搭|建|风格|画|设计|来一个|造一个|scene|build|style|layout/;

function rawLayout(preset: StylePreset): unknown {
  switch (preset) {
    case "gufeng":
      return {
        label: "古风庭院",
        style: "gufeng",
        terrain: { size: 40, hills: 0.25, roughness: 0.3 },
        groundColor: "#9bc98a",
        timeOfDay: "dawn",
        fog: 0.2,
        buildings: [
          { kind: "pavilion", x: 0, z: -4, rot: 0, scale: 1.2 },
          { kind: "cottage", x: -5, z: 2, rot: 0.4, scale: 1 },
          { kind: "cottage", x: 5, z: 2, rot: -0.3, scale: 1 },
        ],
        trees: [
          { kind: "round", x: 6, z: 5, scale: 1.1 },
          { kind: "round", x: -6, z: 5.5, scale: 1 },
        ],
        groves: [
          { kind: "bamboo", cx: -9, cz: -6, radius: 3.2, count: 10 },
          { kind: "bamboo", cx: 9, cz: -5.5, radius: 2.8, count: 8 },
        ],
        paths: [
          { x: 0, z: 0, w: 1.6, d: 9 },
          { x: 0, z: 3, w: 7, d: 1.6 },
        ],
        props: [
          { kind: "lantern", x: -1.4, z: 1.2 },
          { kind: "lantern", x: 1.4, z: 1.2 },
          { kind: "rock", x: 3, z: -2 },
          { kind: "rock", x: -3.5, z: -1.5 },
        ],
      };
    case "pastoral":
      return {
        label: "田园牧场",
        style: "pastoral",
        terrain: { size: 40, hills: 0.35, roughness: 0.35 },
        groundColor: "#e8d9b5",
        timeOfDay: "day",
        fog: 0.12,
        buildings: [
          { kind: "cottage", x: -4, z: -4, rot: 0.3, scale: 1.2 },
          { kind: "cottage", x: 4.5, z: -3, rot: -0.5, scale: 0.9 },
          { kind: "windmill", x: 11, z: -8, rot: 0.2, scale: 0.85 },
        ],
        trees: [{ kind: "round", x: 0, z: -6.5, scale: 1.3 }],
        groves: [
          { kind: "round", cx: 8, cz: 4, radius: 3.5, count: 9 },
          { kind: "round", cx: -8.5, cz: 4, radius: 3, count: 7 },
        ],
        paths: [{ x: 0, z: 1, w: 1.8, d: 12 }],
        water: [{ x: -1, z: 5.5, w: 6, d: 4 }],
        props: [
          { kind: "fence", x: 2.5, z: -6.5 },
          { kind: "fence", x: -2.5, z: -6.5 },
          { kind: "rock", x: 5.5, z: 6.5 },
        ],
      };
    case "forest":
      return {
        label: "森林幽居",
        style: "forest",
        terrain: { size: 42, hills: 0.6, roughness: 0.55 },
        groundColor: "#c8d6b8",
        timeOfDay: "day",
        fog: 0.32,
        buildings: [{ kind: "cottage", x: 0, z: 3, rot: 0, scale: 1.1 }],
        groves: [
          { kind: "pine", cx: -8, cz: -5, radius: 5, count: 22 },
          { kind: "pine", cx: 8, cz: -4.5, radius: 4.5, count: 18 },
          { kind: "pine", cx: -7, cz: 6, radius: 4, count: 14 },
          { kind: "round", cx: 7.5, cz: 6, radius: 3.6, count: 12 },
        ],
        paths: [{ x: 0, z: 0, w: 1.4, d: 10 }],
        props: [
          { kind: "rock", x: -2, z: -2 },
          { kind: "rock", x: 2.5, z: 1 },
          { kind: "logs", x: -3.6, z: 1.8 },
          { kind: "stump", x: 3.4, z: -4.6 },
        ],
      };
    case "snow":
      return {
        label: "雪原孤灯",
        style: "snow",
        terrain: { size: 42, hills: 0.5, roughness: 0.45 },
        groundColor: "#f0f4f8",
        timeOfDay: "dawn",
        fog: 0.22,
        buildings: [{ kind: "cottage", x: 0, z: -3, rot: 0.2, scale: 1.15 }],
        groves: [
          { kind: "pine", cx: -7.5, cz: -3.5, radius: 4.2, count: 16 },
          { kind: "pine", cx: 7.5, cz: -4, radius: 4, count: 14 },
          { kind: "pine", cx: 0, z: 8, radius: 4.5, count: 12 },
        ],
        paths: [{ x: 0, z: 1, w: 1.6, d: 9 }],
        props: [
          { kind: "rock", x: -3, z: 3 },
          { kind: "rock", x: 4, z: 4 },
          { kind: "lantern", x: 2.2, z: -1.2 },
        ],
      };
    case "jiangnan":
      return {
        label: "江南水乡",
        style: "jiangnan",
        terrain: { size: 42, hills: 0.1, roughness: 0.2 },
        groundColor: "#c3d6a0",
        timeOfDay: "dawn",
        fog: 0.34,
        buildings: [
          { kind: "cottage", x: -9, z: -6, rot: 0.25, scale: 1.05 },
          { kind: "cottage", x: 8, z: -6, rot: -0.2, scale: 1 },
          { kind: "watermill", x: -8, z: 8, rot: 0.5, scale: 1 },
          { kind: "cottage", x: 9, z: 7, rot: -0.4, scale: 0.95 },
        ],
        trees: [{ kind: "round", x: -13, z: 0, scale: 1.2 }],
        groves: [{ kind: "bamboo", cx: 13, cz: -11, radius: 3, count: 9 }],
        water: [
          { x: 0, z: 2, w: 4, d: 14 },
          { x: -13, z: 1, w: 5, d: 5 },
        ],
        paths: [{ x: -4.5, z: -6, w: 1.4, d: 8 }],
        props: [
          { kind: "bridge", x: 0, z: 2 },
          { kind: "lantern", x: -6.2, z: -4.6 },
          { kind: "lantern", x: 5.4, z: 4.2 },
          { kind: "rock", x: 3.4, z: -2.8 },
          { kind: "stall", x: 5.6, z: -8.5, scale: 0.9 },
        ],
      };
    case "autumn":
      return {
        label: "秋林小径",
        style: "autumn",
        terrain: { size: 42, hills: 0.45, roughness: 0.4 },
        groundColor: "#d6c48a",
        timeOfDay: "dusk",
        fog: 0.25,
        buildings: [
          { kind: "cottage", x: 0, z: -3, rot: 0.2, scale: 1.1 },
          { kind: "pavilion", x: -8, z: 4, rot: 0, scale: 0.9 },
        ],
        trees: [{ kind: "round", x: 6, z: 2, scale: 1.2 }],
        groves: [
          { kind: "round", cx: -8, cz: -6, radius: 5, count: 20 },
          { kind: "round", cx: 9, cz: -4, radius: 4.5, count: 18 },
          { kind: "round", cx: 6, cz: 8, radius: 3.6, count: 12 },
        ],
        paths: [{ x: 0, z: 1, w: 1.5, d: 12 }],
        props: [
          { kind: "logs", x: -3.6, z: 2.4 },
          { kind: "stump", x: 3.4, z: -6.4 },
          { kind: "lantern", x: 1.6, z: 0.6 },
          { kind: "rock", x: -2, z: -1.5 },
        ],
      };
  }
}

/** Preset → clean v2 layout (ids stamped, groves expanded, camera plan added). */
export function layoutFor(preset: StylePreset): SceneLayout {
  return sanitizeLayout(rawLayout(preset)).layout;
}
