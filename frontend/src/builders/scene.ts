import * as THREE from "three";
import { kitInstance, kitScatterGeo } from "./kit";

/**
 * Cinematic stylized-scene generator driven by layout parameters.
 * Prompt → layout JSON → deterministic meshes + atmosphere: gradient sky
 * dome, time-of-day fog, vertex-lit rolling terrain with carved water
 * basins, reflective water, stone-slab paths, instanced grass, night
 * stars + window glow. Every patch produces a fresh deterministic scene.
 */

export type TimeOfDay = "dawn" | "day" | "dusk" | "night";
export type StylePreset = "gufeng" | "pastoral" | "forest" | "snow" | "jiangnan" | "autumn";
export type TreeKind = "round" | "bamboo" | "pine";
export type BuildingKind = "cottage" | "pavilion" | "windmill" | "watermill" | "tower";
export type PropKind = "lantern" | "rock" | "fence" | "bridge" | "tent" | "stall" | "banner" | "logs" | "stump" | "fountain";

export interface BldgSpot { id?: string; kind: BuildingKind; x: number; z: number; rot?: number; scale?: number }
export interface TreeSpot { id?: string; kind: TreeKind; x: number; z: number; scale?: number }
export interface RectSpot { id?: string; x: number; z: number; w: number; d: number }
export interface PropSpot { id?: string; kind: PropKind; x: number; z: number; scale?: number }
/** Authoring sugar — "a grove of bamboo west of the house" instead of 14 coordinates.
 *  sanitizeLayout expands groves into explicit trees on ingest. */
export interface GroveSpec { id?: string; kind: TreeKind; cx: number; cz: number; radius: number; count: number; scale?: number }
/** GLB from the reconstruction library, auto-fitted to targetSize at ground level. */
export interface ModelRef { id?: string; jobId: string; x: number; z: number; rot?: number; targetSize?: number }
export interface CameraShot { pos: [number, number, number]; look: [number, number, number]; dur?: number }
export interface CameraPlan { shots: CameraShot[]; loop?: boolean }

export interface SceneLayout {
  label?: string;
  style?: StylePreset; // explicit since v2 — drives the palette (hex inference is legacy fallback)
  terrain?: { size?: number; hills?: number; roughness?: number };
  groundColor: string;
  timeOfDay?: TimeOfDay;
  fog?: number; // 0 clear .. 0.9 thick
  buildings: BldgSpot[];
  trees: TreeSpot[];
  paths?: RectSpot[];
  water?: RectSpot[];
  props?: PropSpot[];
  groves?: GroveSpec[];
  models?: ModelRef[];
  camera?: CameraPlan;
}

/** studio default atmosphere — restored when no stylized scene is mounted */
export const STUDIO_FOG = { color: "#0b0e14", near: 60, far: 220 };

/* ---------- deterministic noise (no Math.random anywhere) ---------- */

function hash2(x: number, z: number): number {
  const s = Math.sin(x * 127.1 + z * 311.7) * 43758.5453;
  return s - Math.floor(s); // [0,1)
}

function vnoise(x: number, z: number): number {
  const xi = Math.floor(x), zi = Math.floor(z);
  const xf = x - xi, zf = z - zi;
  const u = xf * xf * (3 - 2 * xf), v = zf * zf * (3 - 2 * zf);
  const a = hash2(xi, zi), b = hash2(xi + 1, zi), c = hash2(xi, zi + 1), d = hash2(xi + 1, zi + 1);
  return (a + (b - a) * u + (c - a) * v + (a - b - c + d) * u * v) * 2 - 1; // [-1,1]
}

function smoothstep(a: number, b: number, x: number): number {
  const t = Math.min(1, Math.max(0, (x - a) / (b - a)));
  return t * t * (3 - 2 * t);
}

/* ---------- time-of-day atmosphere presets ---------- */

interface TimeAtmo {
  skyTop: string; skyHorizon: string;
  fogColor: string;
  hemiIntensity: number; hemiSky: string; hemiGround: string;
  waterColor: string;
  glow: number; // window/lantern emissive strength
  stars: boolean;
  sunIntensity: number; sunColor: string;
  ambient: number; envIntensity: number;
}

const TIME: Record<TimeOfDay, TimeAtmo> = {
  dawn:  { skyTop: "#5f7ab4", skyHorizon: "#f4c9a2", fogColor: "#e3c3a4", hemiIntensity: 0.42, hemiSky: "#ffd9b0", hemiGround: "#6b6353", waterColor: "#5f95c9", glow: 0.5,  stars: false, sunIntensity: 1.5,  envIntensity: 0.55,  sunColor: "#ffd9a8", ambient: 0.22 },
  day:   { skyTop: "#6aa7dd", skyHorizon: "#dfe9ef", fogColor: "#d5e2ea", hemiIntensity: 0.5,  hemiSky: "#cfe4ff", hemiGround: "#8a8168", waterColor: "#4f9bd0", glow: 0.12, stars: false, sunIntensity: 1.7,  envIntensity: 0.5,  sunColor: "#fff2dd", ambient: 0.35 },
  dusk:  { skyTop: "#3f4470", skyHorizon: "#f2926a", fogColor: "#c98f78", hemiIntensity: 0.34, hemiSky: "#ffb284", hemiGround: "#4f4a3f", waterColor: "#48719d", glow: 0.85, stars: false, sunIntensity: 1.1,  envIntensity: 0.35,  sunColor: "#ff9c6a", ambient: 0.22 },
  night: { skyTop: "#0a1026", skyHorizon: "#16233a", fogColor: "#0e1728", hemiIntensity: 0.2,  hemiSky: "#3a4a72", hemiGround: "#14161c", waterColor: "#17304e", glow: 1.0,  stars: true,  sunIntensity: 0.22, envIntensity: 0.06, sunColor: "#8a97c9", ambient: 0.12 },
};

export interface Atmosphere {
  color: string; near: number; far: number;
  sunIntensity: number; sunColor: string; ambient: number; envIntensity: number;
}

export function sceneAtmosphere(layout: SceneLayout): Atmosphere {
  const t = TIME[layout.timeOfDay ?? "day"];
  const density = Math.min(0.9, Math.max(0, layout.fog ?? 0.15));
  const far = 420 - density * 300; // clear 420 → thick 150
  return {
    color: t.fogColor, near: Math.max(18, far * 0.08), far,
    sunIntensity: t.sunIntensity, sunColor: t.sunColor, ambient: t.ambient,
    envIntensity: t.envIntensity,
  };
}

/* ---------- shared mesh helpers ---------- */

function box(w: number, h: number, d: number, x: number, y: number, z: number, color: string, rotY = 0): THREE.Mesh {
  const m = new THREE.Mesh(
    new THREE.BoxGeometry(w, h, d),
    new THREE.MeshStandardMaterial({ color, roughness: 0.78, metalness: 0.02 }),
  );
  m.position.set(x, y, z);
  m.rotation.y = rotY;
  m.castShadow = true;
  m.receiveShadow = true;
  return m;
}

function cyl(rTop: number, rBot: number, h: number, x: number, y: number, z: number, color: string, rough = 0.55): THREE.Mesh {
  const m = new THREE.Mesh(
    new THREE.CylinderGeometry(rTop, rBot, h, 12),
    new THREE.MeshStandardMaterial({ color, roughness: rough }),
  );
  m.position.set(x, y, z);
  m.castShadow = true;
  return m;
}

function ball(r: number, x: number, y: number, z: number, color: string, rough = 0.85): THREE.Mesh {
  const m = new THREE.Mesh(
    new THREE.SphereGeometry(r, 14, 14),
    new THREE.MeshStandardMaterial({ color, roughness: rough }),
  );
  m.position.set(x, y, z);
  m.castShadow = true;
  return m;
}

/* ---------- zone queries (keep flat/dry where things stand) ---------- */

function pathEdgeDist(p: { x: number; z: number; w: number; d: number }, x: number, z: number): number {
  const dx = Math.max(0, Math.abs(x - p.x) - p.w / 2);
  const dz = Math.max(0, Math.abs(z - p.z) - p.d / 2);
  return Math.hypot(dx, dz);
}

function waterEdgeDist(w: { x: number; z: number; w: number; d: number }, x: number, z: number): number {
  return pathEdgeDist(w, x, z);
}

export function zoneBlocked(layout: SceneLayout, x: number, z: number): boolean {
  for (const b of layout.buildings) if (Math.hypot(x - b.x, z - b.z) < 3.2) return true;
  for (const p of layout.paths ?? []) if (pathEdgeDist(p, x, z) < 0.8) return true;
  for (const w of layout.water ?? []) if (waterEdgeDist(w, x, z) < 1.0) return true;
  return false;
}

/** Water plane height, lakebed depth and bank falloff width. The bank rises
 *  from WATER_BOTTOM to the surrounding ground across WATER_BANK, so the water
 *  plane at WATER_LEVEL always meets terrain — never a floating slab. */
export const WATER_LEVEL = -0.32;
export const WATER_BOTTOM = -0.68;
const WATER_BANK = 1.1;

/** Terrain height at (x,z) — the exact math buildTerrain renders, so trees and
 *  buildings sit on the ground instead of floating over hills. Deterministic. */
export function heightAt(layout: SceneLayout, x: number, z: number): number {
  const hills = Math.min(1.3, Math.max(0, layout.terrain?.hills ?? 0.3));
  const rough = Math.min(1, Math.max(0, layout.terrain?.roughness ?? 0.3));
  let h =
    vnoise(x * 0.045 + 7.3, z * 0.045 + 2.9) * hills * 3.4 +
    vnoise(x * 0.11 + 13, z * 0.11 + 5) * hills * rough * 1.1 +
    vnoise(x * 0.31, z * 0.31) * rough * 0.22;
  // keep building yards and paths walkable: flatten
  let flat = 0;
  for (const b of layout.buildings) flat = Math.max(flat, 1 - smoothstep(2.2, 4.6, Math.hypot(x - b.x, z - b.z)));
  for (const p of layout.paths ?? []) flat = Math.max(flat, 1 - smoothstep(0.4, 2.4, pathEdgeDist(p, x, z)));
  h *= 1 - flat * 0.85;
  // carve smooth basins under water — banks meet the waterline so the shore
  // is a clean gradient, not a floating slab edge
  let basin = 0;
  for (const w of layout.water ?? []) basin = Math.max(basin, 1 - smoothstep(0.0, WATER_BANK, waterEdgeDist(w, x, z)));
  if (basin > 0) h = h * (1 - basin) + WATER_BOTTOM * basin;
  return h;
}

/** Lowest ground level under a footprint (center + corners) — buildings sit at
 *  the lowest point so foundations never float on a slope. */
function groundLevelForFootprint(layout: SceneLayout, x: number, z: number, halfW: number, halfD: number): number {
  let y = heightAt(layout, x, z);
  for (const [dx, dz] of [[halfW, halfD], [-halfW, halfD], [halfW, -halfD], [-halfW, -halfD]]) {
    y = Math.min(y, heightAt(layout, x + dx, z + dz));
  }
  return y;
}

/* ---------- sky dome + stars ---------- */

function buildSky(atmo: TimeAtmo): THREE.Group {
  const g = new THREE.Group();
  g.name = "sf-sky";
  const R = 300;
  const geo = new THREE.SphereGeometry(R, 32, 20);
  const pos = geo.attributes.position as THREE.BufferAttribute;
  const colors = new Float32Array(pos.count * 3);
  const top = new THREE.Color(atmo.skyTop), horizon = new THREE.Color(atmo.skyHorizon);
  const tmp = new THREE.Color();
  for (let i = 0; i < pos.count; ++i) {
    const y = pos.getY(i) / R;
    const t = smoothstep(-0.06, 0.42, y);
    tmp.copy(horizon).lerp(top, t);
    colors[i * 3] = tmp.r; colors[i * 3 + 1] = tmp.g; colors[i * 3 + 2] = tmp.b;
  }
  geo.setAttribute("color", new THREE.BufferAttribute(colors, 3));
  const sky = new THREE.Mesh(
    geo,
    new THREE.MeshBasicMaterial({ vertexColors: true, side: THREE.BackSide, fog: false, depthWrite: false }),
  );
  sky.name = "sf-sky";
  g.add(sky);
  if (atmo.stars) {
    const pts: number[] = [];
    for (let i = 0; i < 240; ++i) {
      const a = hash2(i * 3.1, i * 7.7) * Math.PI * 2;
      const y = 0.22 + hash2(i * 1.3, i * 9.2) * 0.72;
      const r = Math.sqrt(Math.max(0, 1 - y * y));
      pts.push(Math.cos(a) * r * R * 0.96, y * R * 0.96, Math.sin(a) * r * R * 0.96);
    }
    const sg = new THREE.BufferGeometry();
    sg.setAttribute("position", new THREE.Float32BufferAttribute(pts, 3));
    g.add(
      new THREE.Points(
        sg,
        new THREE.PointsMaterial({ color: "#d7e2ff", size: 1.7, sizeAttenuation: false, fog: false, transparent: true, opacity: 0.85 }),
      ),
    );
  }
  return g;
}

/* ---------- terrain heightfield with vertex grading ---------- */

let groundTex: THREE.CanvasTexture | null = null;

/** Tileable grain + speckle texture multiplied over the vertex-graded ground,
 *  so large open fields read as soil/grass instead of a flat color. Built once
 *  from deterministic hashes; null outside a DOM (tests, SSR). */
function groundNoiseTexture(): THREE.CanvasTexture | null {
  if (groundTex) return groundTex;
  if (typeof document === "undefined") return null;
  const N = 128;
  const canvas = document.createElement("canvas");
  canvas.width = N;
  canvas.height = N;
  const ctx = canvas.getContext("2d");
  if (!ctx) return null;
  const img = ctx.createImageData(N, N);
  for (let y = 0; y < N; ++y) {
    for (let x = 0; x < N; ++x) {
      const coarse = vnoise(x * 0.09, y * 0.09) * 0.5 + 0.5;
      const fine = hash2(x * 1.3 + 0.7, y * 1.7 + 0.3);
      const speck = hash2(x * 9.1 + 3.3, y * 7.3 + 1.1) > 0.97 ? -0.25 : 0;
      const v = Math.min(1, Math.max(0, 0.88 + coarse * 0.1 + (fine - 0.5) * 0.12 + speck));
      const i = (y * N + x) * 4;
      img.data[i] = 255 * v;
      img.data[i + 1] = 255 * v;
      img.data[i + 2] = 255 * v;
      img.data[i + 3] = 255;
    }
  }
  ctx.putImageData(img, 0, 0);
  const tex = new THREE.CanvasTexture(canvas);
  tex.wrapS = THREE.RepeatWrapping;
  tex.wrapT = THREE.RepeatWrapping;
  groundTex = tex;
  return tex;
}

let stoneTex: THREE.CanvasTexture | null = null;

/** Masonry texture shared by every tower stone: colour blotches plus
 *  staggered mortar lines (horizontal course seams + offset vertical
 *  joints), so primitive panels read as stacked rock instead of flat
 *  colour. Built once; null outside a DOM (tests, SSR). */
function stoneNoiseTexture(): THREE.CanvasTexture | null {
  if (stoneTex) return stoneTex;
  if (typeof document === "undefined") return null;
  const N = 128;
  const canvas = document.createElement("canvas");
  canvas.width = N;
  canvas.height = N;
  const ctx = canvas.getContext("2d");
  if (!ctx) return null;
  const img = ctx.createImageData(N, N);
  const COURSE = 22; // horizontal seam every ~1/6 of the panel height
  for (let py = 0; py < N; ++py) {
    for (let px = 0; px < N; ++px) {
      const blotch = vnoise(px * 0.06, py * 0.06) * 0.5 + 0.5;
      const fine = hash2(px * 1.1 + 4.7, py * 1.9 + 2.3);
      // vertical joints, staggered half a block between courses
      const band = Math.floor(py / COURSE);
      const jx = Math.abs(((px + band * 16) % 32) - 16) > 14.4 ? -0.14 : 0;
      const jy = py % COURSE < 1.7 ? -0.2 : 0;
      const v = Math.min(1, Math.max(0, 0.9 + blotch * 0.08 + (fine - 0.5) * 0.1 + jx + jy));
      const i = (py * N + px) * 4;
      img.data[i] = 255 * v;
      img.data[i + 1] = 255 * v;
      img.data[i + 2] = 255 * v;
      img.data[i + 3] = 255;
    }
  }
  ctx.putImageData(img, 0, 0);
  const tex = new THREE.CanvasTexture(canvas);
  tex.wrapS = THREE.RepeatWrapping;
  tex.wrapT = THREE.RepeatWrapping;
  stoneTex = tex;
  return tex;
}

function buildTerrain(layout: SceneLayout): THREE.Mesh {
  const size = layout.terrain?.size ?? 40;
  const SEG = 128;
  const geo = new THREE.PlaneGeometry(size, size, SEG, SEG);
  geo.rotateX(-Math.PI / 2);
  const pos = geo.attributes.position as THREE.BufferAttribute;
  const colors = new Float32Array(pos.count * 3);
  const base = new THREE.Color(layout.groundColor);
  const sand = new THREE.Color("#d8c69a");
  const rock = new THREE.Color("#8b8f95");
  const snowTint = new THREE.Color("#f2f6fb");
  const isSnow = inferStyle(layout) === "snow";
  const waters = layout.water ?? [];
  const paths = layout.paths ?? [];
  const c = new THREE.Color();
  for (let i = 0; i < pos.count; ++i) {
    const x = pos.getX(i), z = pos.getZ(i);
    const h = heightAt(layout, x, z);
    pos.setY(i, h);
    // vertex color grading
    const n = vnoise(x * 0.16 + 40, z * 0.16 + 9);
    c.copy(base).offsetHSL(0, 0, n * 0.035);
    let shoreDist = Infinity;
    for (const w of waters) shoreDist = Math.min(shoreDist, waterEdgeDist(w, x, z));
    const shore = 1 - smoothstep(0.6, 2.6, shoreDist);
    c.lerp(sand, shore * 0.55);
    // wet dark band right at the shoreline
    const wet = 1 - smoothstep(0.05, 0.9, shoreDist);
    c.multiplyScalar(1 - wet * 0.18);
    // worn dirt tint under paths
    let pathDist = Infinity;
    for (const p of paths) pathDist = Math.min(pathDist, pathEdgeDist(p, x, z));
    const dirt = 1 - smoothstep(0.15, 1.1, pathDist);
    c.lerp(new THREE.Color("#a58a5c"), dirt * 0.4);
    c.lerp(rock, smoothstep(1.7, 3.0, h) * 0.5);
    if (isSnow) c.lerp(snowTint, smoothstep(0.4, 1.6, h) * 0.75);
    c.multiplyScalar(0.9);
    colors[i * 3] = c.r; colors[i * 3 + 1] = c.g; colors[i * 3 + 2] = c.b;
  }
  geo.setAttribute("color", new THREE.BufferAttribute(colors, 3));
  geo.computeVertexNormals();
  const map = groundNoiseTexture();
  if (map) map.repeat.set(size / 5, size / 5);
  const mesh = new THREE.Mesh(
    geo,
    new THREE.MeshStandardMaterial({ vertexColors: true, map: map ?? null, roughness: 0.96, metalness: 0 }),
  );
  mesh.receiveShadow = true;
  mesh.position.y = -0.02;
  return mesh;
}

/* ---------- water ---------- */

/** Shared clock driving the water's vertex wobble — SceneContents ticks it
 *  every frame (kept as an object so the shader uniform binds by reference). */
export const WATER_CLOCK = { value: 0 };

function buildWater(w: { x: number; z: number; w: number; d: number }, atmo: TimeAtmo): THREE.Mesh {
  // vertex-colored shore gradient: deep center → pale shallow rim, so water
  // meets the bank as a soft gradient instead of a hard slab edge
  const geo = new THREE.PlaneGeometry(1, 1, 24, 24).rotateX(-Math.PI / 2);
  const uv = geo.attributes.uv as THREE.BufferAttribute;
  const colors = new Float32Array(uv.count * 3);
  const deep = new THREE.Color(atmo.waterColor);
  const shallow = deep.clone().lerp(new THREE.Color("#cfe8ea"), 0.55);
  const tmp = new THREE.Color();
  for (let i = 0; i < uv.count; ++i) {
    const u = uv.getX(i), v = uv.getY(i);
    // distance to the nearest edge in UV space (banks run along all four sides)
    const edge = Math.min(u, 1 - u, v, 1 - v);
    const shore = 1 - smoothstep(0.0, 0.16, edge);
    tmp.copy(deep).lerp(shallow, shore);
    colors[i * 3] = tmp.r;
    colors[i * 3 + 1] = tmp.g;
    colors[i * 3 + 2] = tmp.b;
  }
  geo.setAttribute("color", new THREE.BufferAttribute(colors, 3));

  const mat = new THREE.MeshStandardMaterial({
    vertexColors: true,
    roughness: 0.12,
    metalness: 0.5,
    transparent: true,
    opacity: 0.86,
    envMapIntensity: 1.35,
  });
  // gentle two-axis swell — injected into the standard vertex stage
  mat.onBeforeCompile = (shader) => {
    shader.uniforms.uTime = WATER_CLOCK;
    shader.vertexShader =
      "uniform float uTime;\n" +
      shader.vertexShader.replace(
        "#include <begin_vertex>",
        `#include <begin_vertex>
         transformed.y += sin(transformed.x * 9.0 + uTime * 1.6) * 0.02
                        + sin(transformed.z * 7.0 + uTime * 1.1) * 0.02;`,
      );
  };
  const mesh = new THREE.Mesh(geo, mat);
  mesh.scale.set(w.w, 1, w.d);
  mesh.position.set(w.x, WATER_LEVEL, w.z);
  mesh.receiveShadow = true;
  return mesh;
}

/* ---------- paths: jittered stone slabs ---------- */

function buildPathSlabs(p: { x: number; z: number; w: number; d: number }, palette: Record<string, string>, layout: SceneLayout): THREE.Group {
  const g = new THREE.Group();
  const vertical = p.d >= p.w;
  const len = vertical ? p.d : p.w;
  const n = Math.max(2, Math.floor(len / 1.15));
  for (let i = 0; i <= n; ++i) {
    const t = -len / 2 + (i / n) * len;
    const jx = (hash2(i * 3.7 + p.x, p.z) - 0.5) * 0.22;
    const jz = (hash2(i * 5.1 + p.z, p.x) - 0.5) * 0.22;
    const sw = p.w * 0.72 + (hash2(i * 1.9, i * 2.4) - 0.5) * 0.12;
    const x = vertical ? p.x + jx : p.x + t + jx;
    const z = vertical ? p.z + t + jz : p.z + jz;
    const shade = 0.86 + hash2(i * 2.3, i * 1.7) * 0.16;
    const slab = box(sw, 0.1, vertical ? sw : 0.8, x, heightAt(layout, x, z) + 0.04, z, palette.stone);
    (slab.material as THREE.MeshStandardMaterial).color.multiplyScalar(shade);
    slab.rotation.y = (hash2(i * 8.8, i * 4.4) - 0.5) * 0.35;
    g.add(slab);
  }
  return g;
}

/* ---------- buildings ---------- */

export function buildCottage(x: number, z: number, rot: number, scale: number, palette: Record<string, string>, glow: number, y = 0): THREE.Group {
  const g = new THREE.Group();
  const W = 3, D = 2.4, H = 1.8;
  // stone foundation + plaster walls
  g.add(box(W + 0.5, 0.32, D + 0.5, 0, 0.16, 0, palette.stone));
  g.add(box(W - 0.4, H, D - 0.4, 0, 0.32 + H / 2, 0, palette.wall));
  // timber frame: corner posts + top plate
  for (const px of [-W / 2 + 0.28, W / 2 - 0.28]) {
    for (const pz of [-D / 2 + 0.28, D / 2 - 0.28]) {
      g.add(box(0.15, H, 0.15, px, 0.32 + H / 2, pz, palette.frame));
    }
  }
  g.add(box(W - 0.2, 0.14, D - 0.2, 0, 0.32 + H, 0, palette.frame));
  // roof: two slabs meeting at ridge + triangular gables + ridge beam
  const roofH = 1.05, over = 0.45;
  const slope = Math.hypot(D / 2 + over, roofH);
  for (const sgn of [-1, 1]) {
    const slab = new THREE.Mesh(
      new THREE.BoxGeometry(W + over * 2, 0.12, slope),
      new THREE.MeshStandardMaterial({ color: palette.roof, roughness: 0.88 }),
    );
    slab.position.set(0, 0.32 + H + roofH / 2, (sgn * (D / 2 + over)) / 2.1);
    slab.rotation.x = sgn * Math.atan2(roofH, D / 2 + over);
    slab.castShadow = true;
    g.add(slab);
  }
  const shape = new THREE.Shape();
  shape.moveTo(-(W / 2 - 0.05), 0);
  shape.lineTo(W / 2 - 0.05, 0);
  shape.lineTo(0, roofH - 0.08);
  shape.closePath();
  const gableGeo = new THREE.ExtrudeGeometry(shape, { depth: 0.14, bevelEnabled: false });
  for (const sgn of [-1, 1]) {
    const gable = new THREE.Mesh(gableGeo, new THREE.MeshStandardMaterial({ color: palette.wall, roughness: 0.9 }));
    gable.position.set(0, 0.32 + H, sgn * (D / 2 - 0.22) - 0.07);
    gable.castShadow = true;
    g.add(gable);
  }
  g.add(box(W + over * 2, 0.1, 0.14, 0, 0.32 + H + roofH + 0.03, 0, palette.frame));
  // chimney
  g.add(box(0.32, 1.0, 0.32, W / 2 - 0.65, 0.32 + H + roofH * 0.62, -0.45, palette.stone));
  // door + glowing windows
  g.add(box(0.55, 0.95, 0.08, 0, 0.32 + 0.48, D / 2 - 0.16, palette.frame));
  const winMat = new THREE.MeshStandardMaterial({
    color: "#ffe9b3",
    emissive: "#ffbe5a",
    emissiveIntensity: glow * 0.9,
    roughness: 0.4,
  });
  for (const wx of [-W / 2 + 0.85, W / 2 - 0.85]) {
    const win = new THREE.Mesh(new THREE.BoxGeometry(0.5, 0.5, 0.06), winMat);
    win.position.set(wx, 0.32 + H * 0.62, D / 2 - 0.08);
    g.add(win);
  }
  g.position.set(x, y, z);
  g.rotation.y = rot;
  g.scale.setScalar(scale);
  return g;
}

function buildPavilionHex(x: number, z: number, rot: number, scale: number, palette: Record<string, string>, y = 0): THREE.Group {
  const g = new THREE.Group();
  const R = 1.5, colH = 2.1;
  g.add(box(R * 2.1, 0.3, R * 2.1, 0, 0.15, 0, palette.stone));
  for (let i = 0; i < 6; ++i) {
    const a = (i / 6) * Math.PI * 2;
    g.add(cyl(0.12, 0.13, colH, Math.cos(a) * R, 0.3 + colH / 2, Math.sin(a) * R, palette.column));
  }
  const roof = new THREE.Mesh(
    new THREE.ConeGeometry(R * 1.3, 1.5, 6),
    new THREE.MeshStandardMaterial({ color: palette.roof, roughness: 0.85 }),
  );
  roof.position.y = 0.3 + colH + 0.75;
  roof.castShadow = true;
  g.add(roof);
  const finial = ball(0.15, 0, 0.3 + colH + 1.55, 0, palette.gold ?? "#c8a44d", 0.35);
  g.add(finial);
  g.position.set(x, y, z);
  g.rotation.y = rot;
  g.scale.setScalar(scale);
  return g;
}

/* ---------- stone tower (octagonal pagoda, detail showpiece) ---------- */

/** Per-stone material for the tower: base stone tinted toward dark/moss by a
 *  per-block hash, all sharing the masonry texture. */
function towerStoneMat(
  stone: THREE.Color, seed: number, mossy = 0,
): THREE.MeshStandardMaterial {
  const wob = hash2(seed * 1.3, seed * 2.7);
  const col = stone.clone()
    .lerp(stone.clone().multiplyScalar(0.6), 0.25 + wob * 0.45)
    .lerp(new THREE.Color("#7d8a6a"), mossy * wob);
  return new THREE.MeshStandardMaterial({ color: col, roughness: 0.93, map: stoneNoiseTexture() });
}

/** Octagonal pagoda built block by block — the answer to "模型细节不够".
 *  Battered plinth with steps, five tapering courses of per-block masonry
 *  (each panel carries its own tint wobble + radial offset so walls read as
 *  staggered stonework), corbelled stone eaves with corner tips, an arched
 *  doorway, slit windows that glow at night, and a wheel-and-orb finial. */
export function buildStoneTower(
  x: number, z: number, rot: number, scale: number,
  palette: Record<string, string>, glow: number, y = 0,
): THREE.Group {
  const g = new THREE.Group();
  const stone = new THREE.Color(palette.stone ?? "#b9b1a0");
  const eaveCol = stone.clone().multiplyScalar(0.52);
  const eaveMat = new THREE.MeshStandardMaterial({ color: eaveCol, roughness: 0.95, map: stoneNoiseTexture() });

  const oct = (rTop: number, rBot: number, h: number, py: number, mat: THREE.Material): THREE.Mesh => {
    const m = new THREE.Mesh(new THREE.CylinderGeometry(rTop, rBot, h, 8), mat);
    m.position.y = py;
    m.castShadow = true;
    m.receiveShadow = true;
    return m;
  };
  const faceA = (f: number) => (f / 8) * Math.PI * 2 + Math.PI / 8; // face-center angles of the octagon

  // battered plinth + front steps + fallen rubble
  g.add(oct(1.85, 2.05, 0.3, 0.15, towerStoneMat(stone, 1)));
  g.add(oct(1.7, 1.8, 0.28, 0.44, towerStoneMat(stone, 2, 0.3)));
  for (let st = 0; st < 3; ++st) {
    g.add(box(1.15 - st * 0.2, 0.15, 0.42 - st * 0.1, 0, 0.38 - st * 0.15, 2.1 + st * 0.3, palette.stone));
  }
  for (let k = 0; k < 3; ++k) {
    const a = 0.9 + k * 1.9;
    const rubble = new THREE.Mesh(
      new THREE.IcosahedronGeometry(0.15 + hash2(k, 3) * 0.1, 0),
      towerStoneMat(stone, 40 + k, 0.4),
    );
    rubble.position.set(Math.cos(a) * 2.25, 0.1, Math.sin(a) * 2.25);
    rubble.rotation.set(hash2(k, 9) * 3, hash2(k, 4) * 3, 0);
    rubble.castShadow = true;
    g.add(rubble);
  }

  // five tapering tiers: masonry course → openings → corbelled eave
  const TIERS = 5;
  const tierR = (t: number) => 1.28 * Math.pow(0.9, t);
  const tierH = (t: number) => (t === 0 ? 1.5 : 1.12);
  let ty = 0.58;
  for (let t = 0; t < TIERS; ++t) {
    const r = tierR(t), h = tierH(t);
    const chord = 2 * r * Math.tan(Math.PI / 8);
    for (let f = 0; f < 8; ++f) {
      const a = faceA(f);
      const mat = towerStoneMat(stone, t * 31 + f * 7 + 5, t === 0 ? 0.3 : 0.08);
      const panel = new THREE.Mesh(new THREE.BoxGeometry(chord * 0.96, h, 0.22), mat);
      const rr = r + (hash2(f * 3.1 + t, f * 5.7) - 0.5) * 0.05; // per-block radial wobble = coursed masonry
      panel.position.set(Math.cos(a) * rr, ty + h / 2, Math.sin(a) * rr);
      panel.rotation.y = Math.PI / 2 - a; // box depth axis onto the radial
      panel.castShadow = true;
      panel.receiveShadow = true;
      g.add(panel);
    }
    // openings: arched door on the ground tier, alternating slit windows above
    if (t === 0) {
      const a = faceA(2); // front face, aligned with the steps
      const dark = new THREE.MeshStandardMaterial({ color: "#181410", roughness: 1 });
      const reveal = new THREE.Mesh(new THREE.BoxGeometry(0.6, 0.95, 0.14), dark);
      reveal.position.set(Math.cos(a) * (r + 0.1), ty + 0.48, Math.sin(a) * (r + 0.1));
      reveal.rotation.y = Math.PI / 2 - a;
      g.add(reveal);
      // half-cylinder cap over the doorway (dome up, thickness along the radial)
      const archGeo = new THREE.CylinderGeometry(0.3, 0.3, 0.14, 12, 1, false, 0, Math.PI);
      archGeo.rotateZ(Math.PI / 2);
      const arch = new THREE.Mesh(archGeo, dark);
      arch.position.set(reveal.position.x, ty + 0.95, reveal.position.z);
      arch.rotation.y = -a;
      g.add(arch);
      for (const side of [-1, 1]) {
        g.add(box(0.14, 1.1, 0.26, reveal.position.x + Math.cos(a + Math.PI / 2) * side * 0.37, ty + 0.55, reveal.position.z + Math.sin(a + Math.PI / 2) * side * 0.37, palette.stone));
      }
    } else {
      const faces = t % 2 === 1 ? [1, 5] : [3, 7];
      for (const f of faces) {
        const a = faceA(f);
        const slit = new THREE.Mesh(
          new THREE.BoxGeometry(0.16, 0.6, 0.12),
          new THREE.MeshStandardMaterial({ color: "#181410", roughness: 1 }),
        );
        slit.position.set(Math.cos(a) * (r + 0.08), ty + h * 0.55, Math.sin(a) * (r + 0.08));
        slit.rotation.y = Math.PI / 2 - a;
        g.add(slit);
        const glowBar = new THREE.Mesh(
          new THREE.BoxGeometry(0.07, 0.48, 0.05),
          new THREE.MeshStandardMaterial({
            color: "#ffe9b3", emissive: "#ffbe5a", emissiveIntensity: glow * 0.85, roughness: 0.4,
          }),
        );
        glowBar.position.set(Math.cos(a) * (r + 0.14), ty + h * 0.55, Math.sin(a) * (r + 0.14));
        glowBar.rotation.y = Math.PI / 2 - a;
        g.add(glowBar);
      }
    }
    // corbelled stone eave: two stepping rings + corner tips
    g.add(oct(r + 0.16, r + 0.22, 0.1, ty + h + 0.05, eaveMat));
    g.add(oct(r + 0.34, r + 0.38, 0.08, ty + h + 0.14, eaveMat));
    for (let f = 0; f < 8; ++f) {
      const a = (f / 8) * Math.PI * 2; // corners sit between faces
      const tip = new THREE.Mesh(new THREE.ConeGeometry(0.09, 0.3, 4), eaveMat);
      tip.position.set(Math.cos(a) * (r + 0.34), ty + h + 0.3, Math.sin(a) * (r + 0.34));
      tip.rotation.y = a;
      tip.castShadow = true;
      g.add(tip);
    }
    ty += h + 0.2;
  }

  // finial: seat stone, three wheel discs, gilded orb
  g.add(oct(0.3, 0.4, 0.22, ty + 0.11, eaveMat));
  for (let w = 0; w < 3; ++w) {
    const disc = cyl(0.3 - w * 0.05, 0.32 - w * 0.05, 0.07, 0, ty + 0.32 + w * 0.14, 0, palette.stone);
    g.add(disc);
  }
  g.add(ball(0.15, 0, ty + 0.9, 0, palette.gold ?? "#c8a44d", 0.3));

  g.position.set(x, y, z);
  g.rotation.y = rot;
  g.scale.setScalar(scale);
  return g;
}

/* ---------- trees ---------- */

function buildTree(kind: string, x: number, z: number, scale: number, palette: Record<string, string>, y = 0): THREE.Group {
  const g = new THREE.Group();
  if (kind === "bamboo") {
    const stalks = 3 + ((Math.abs(x * 7 + z * 13) | 0) % 3);
    for (let i = 0; i < stalks; ++i) {
      const ox = ((i % 3) - 1) * 0.22, oz = (((i / 3) | 0) % 2 - 0.5) * 0.22;
      const h = 3.2 + ((i * 31) % 10) / 10;
      g.add(cyl(0.05, 0.06, h, ox, h / 2, oz, palette.bamboo ?? "#7fb069"));
      const leaf = new THREE.Mesh(
        new THREE.SphereGeometry(0.28, 8, 8).scale(1.6, 0.45, 0.7),
        new THREE.MeshStandardMaterial({ color: palette.leaf, roughness: 0.9 }),
      );
      leaf.position.set(ox, h - 0.15, oz);
      leaf.rotation.y = i * 1.3;
      g.add(leaf);
    }
  } else if (kind === "pine") {
    const trunkH = 1.2;
    g.add(cyl(0.1, 0.15, trunkH, 0, trunkH / 2, 0, palette.trunk));
    for (let l = 0; l < 4; ++l) {
      const r = 1.0 - l * 0.22 + (hash2(x + l, z * 3) - 0.5) * 0.08;
      const h = 0.85;
      const cone = new THREE.Mesh(
        new THREE.ConeGeometry(r, h, 10),
        new THREE.MeshStandardMaterial({ color: palette.leaf, roughness: 0.9 }),
      );
      cone.position.set(0, trunkH + l * 0.62 + h / 2, 0);
      cone.castShadow = true;
      g.add(cone);
    }
  } else {
    // round tree: tapered trunk + layered foliage blobs with per-blob tint
    const trunkH = 1.6;
    g.add(cyl(0.13, 0.2, trunkH, 0, trunkH / 2, 0, palette.trunk));
    const leafA = new THREE.Color(palette.leaf);
    const leafB = new THREE.Color(palette.leaf2 ?? palette.leaf);
    const blobs: [number, number, number, number][] = [
      [0, 2.45, 0, 1.05], [0.6, 2.05, 0.32, 0.72], [-0.55, 2.15, -0.28, 0.68],
      [0.15, 3.0, -0.18, 0.58], [-0.3, 2.7, 0.4, 0.55], [0.45, 2.8, 0.15, 0.5],
    ];
    blobs.forEach(([bx, by, bz, br], i) => {
      const t = hash2(x * 3 + i * 11, z * 5 + i * 7);
      const col = leafA.clone().lerp(leafB, t).offsetHSL(0, 0, (t - 0.5) * 0.05);
      g.add(ball(br, bx, by, bz, "#" + col.getHexString(), 0.9));
    });
  }
  g.position.set(x, y, z);
  g.scale.setScalar(scale);
  return g;
}

/* ---------- props ---------- */

function buildProp(kind: string, x: number, z: number, scale: number, palette: Record<string, string>, glow: number, y = 0): THREE.Group {
  const g = new THREE.Group();
  if (kind === "lantern") {
    g.add(cyl(0.045, 0.06, 1.6, 0, 0.8, 0, palette.frame));
    const lamp = new THREE.Mesh(
      new THREE.SphereGeometry(0.28, 12, 12),
      new THREE.MeshStandardMaterial({
        color: "#ffcf6e",
        emissive: "#ff9c3f",
        emissiveIntensity: 0.35 + glow * 1.1,
        roughness: 0.4,
      }),
    );
    lamp.position.set(0, 1.75, 0);
    g.add(lamp);
    g.add(box(0.3, 0.06, 0.3, 0, 2.05, 0, palette.frame));
    if (glow > 0.6) {
      const pl = new THREE.PointLight("#ffb45a", 0.75, 7, 2);
      pl.position.set(0, 1.85, 0);
      g.add(pl);
    }
  } else if (kind === "rock") {
    const rock = new THREE.Mesh(
      new THREE.IcosahedronGeometry(0.5, 1),
      new THREE.MeshStandardMaterial({ color: palette.rock ?? "#8d9199", roughness: 0.95, flatShading: true }),
    );
    rock.position.set(0, 0.25, 0);
    rock.rotation.set((x % 7) / 10, (z % 5) / 7, 0);
    rock.scale.set(1.0 + (hash2(x, z) % 0.6), 0.7, 0.9 + (hash2(z, x) % 0.4));
    rock.castShadow = true;
    g.add(rock);
  } else if (kind === "fence") {
    for (let i = 0; i < 5; ++i) {
      g.add(box(0.09, 0.7, 0.09, -1.2 + i * 0.6, 0.35, 0, palette.frame));
    }
    g.add(box(2.6, 0.08, 0.06, 0, 0.55, 0, palette.frame));
    g.add(box(2.6, 0.08, 0.06, 0, 0.28, 0, palette.frame));
  } else if (kind === "bridge") {
    for (let i = 0; i < 7; ++i) {
      const t = i / 6, arc = Math.sin(t * Math.PI) * 0.55;
      const deckY = 0.35 + arc; // deck height above the waterline base
      g.add(box(0.5, 0.12, 1.6, -2.2 + i * 0.75, deckY, 0, palette.frame));
      // piers rise from the waterline (base) up to the deck — never float
      if (i > 0 && i < 6) g.add(box(0.09, deckY, 0.09, -2.2 + i * 0.75, deckY / 2, 0.7, palette.frame));
    }
  } else if (kind === "logs") {
    for (let row = 0; row < 3; ++row) {
      for (let col = 0; col < 3 - row; ++col) {
        const log = cyl(0.18, 0.18, 1.6, (col - (2 - row) / 2) * 0.4, 0.18 + row * 0.32, 0, palette.trunk, 0.8);
        log.rotation.z = Math.PI / 2;
        g.add(log);
      }
    }
  } else if (kind === "stump") {
    g.add(cyl(0.42, 0.48, 0.55, 0, 0.27, 0, palette.trunk, 0.9));
    g.add(cyl(0.36, 0.36, 0.02, 0, 0.56, 0, "#c99a62", 0.7));
  } else if (kind === "tent") {
    const cone = new THREE.Mesh(
      new THREE.ConeGeometry(1.4, 1.7, 4),
      new THREE.MeshStandardMaterial({ color: palette.roof, roughness: 0.9 }),
    );
    cone.position.y = 0.85;
    cone.rotation.y = Math.PI / 4;
    cone.castShadow = true;
    g.add(cone);
  } else if (kind === "stall") {
    g.add(box(1.8, 0.9, 1.1, 0, 0.45, 0, palette.frame));
    g.add(box(2.2, 0.08, 1.5, 0, 1.95, 0, palette.roof));
    for (const px of [-0.85, 0.85]) g.add(box(0.08, 1.5, 0.08, px, 1.2, 0.6, palette.frame));
    g.add(box(1.9, 0.1, 0.6, 0, 1.0, 0.85, palette.wall));
  } else if (kind === "banner") {
    g.add(cyl(0.035, 0.035, 2.6, 0, 1.3, 0, palette.frame));
    g.add(box(0.5, 0.9, 0.04, 0.28, 1.8, 0, "#b8322a"));
  } else if (kind === "fountain") {
    g.add(cyl(0.9, 1.0, 0.35, 0, 0.18, 0, palette.stone));
    g.add(cyl(0.12, 0.16, 0.9, 0, 0.8, 0, palette.stone));
    g.add(cyl(0.45, 0.45, 0.12, 0, 1.3, 0, palette.stone));
  }
  g.position.set(x, y, z);
  g.scale.setScalar(scale);
  return g;
}

/* ---------- instanced grass + flowers ---------- */

function buildGrass(layout: SceneLayout, palette: Record<string, string>): THREE.Group | null {
  const size = layout.terrain?.size ?? 40;
  // scale tuft count with terrain area (a 40×40 field keeps the historical 320)
  const COUNT = Math.round(THREE.MathUtils.clamp((size * size) / 5, 160, 900));
  const scatter = kitScatterGeo("grass");
  const geo = scatter?.geo ?? new THREE.ConeGeometry(0.05, 0.34, 4).translate(0, 0.17, 0);
  const mat = scatter?.mat ?? new THREE.MeshStandardMaterial({ color: "#ffffff", roughness: 0.92 });
  const baseScale = scatter?.scale ?? 1;
  const mesh = new THREE.InstancedMesh(geo, mat, COUNT);
  mesh.castShadow = false;
  const m = new THREE.Matrix4();
  const q = new THREE.Quaternion();
  const e = new THREE.Euler();
  const col = new THREE.Color();
  const c1 = new THREE.Color(palette.leaf);
  const c2 = new THREE.Color("#b8e078");
  const v = new THREE.Vector3();
  const sv = new THREE.Vector3();
  const flowerRed = kitScatterGeo("flowerRed");
  const flowerYellow = kitScatterGeo("flowerYellow");
  const flowerSpots: { i: number; red: boolean }[] = [];
  let placed = 0;
  for (let i = 0; i < COUNT * 4 && placed < COUNT; ++i) {
    const r = Math.sqrt(hash2(i * 1.7, i * 2.9)) * (size / 2 - 2);
    const a = hash2(i * 3.3, i * 4.1) * Math.PI * 2;
    const x = Math.cos(a) * r, z = Math.sin(a) * r;
    if (zoneBlocked(layout, x, z)) continue;
    const s = (0.7 + hash2(i * 5.5, i * 6.6) * 0.9) * baseScale;
    e.set((hash2(i, i + 1) - 0.5) * 0.4, hash2(i * 9.1, i * 8.3) * Math.PI, (hash2(i + 2, i) - 0.5) * 0.4);
    q.setFromEuler(e);
    v.set(x, heightAt(layout, x, z) + 0.02, z);
    sv.set(s, s, s);
    m.compose(v, q, sv);
    mesh.setMatrixAt(placed, m);
    col.copy(c1).lerp(c2, hash2(i * 7.3, i * 8.8));
    mesh.setColorAt(placed, col);
    // a sprinkle of flowers replaces some tufts
    const flowerRoll = hash2(i * 11.3, i * 2.7);
    if (scatter && flowerRoll > 0.93 && flowerSpots.length < 40) {
      flowerSpots.push({ i, red: hash2(i * 4.9, i * 8.1) > 0.5 });
    }
    ++placed;
  }
  mesh.count = placed;
  mesh.instanceMatrix.needsUpdate = true;
  if (mesh.instanceColor) mesh.instanceColor.needsUpdate = true;
  if (!placed) return null;
  const g = new THREE.Group();
  g.add(mesh);
  // flowers: one instanced mesh per color over the recorded spots
  for (const [label, spec] of [["red", flowerRed], ["yellow", flowerYellow]] as const) {
    const spots = flowerSpots.filter((f) => (label === "red") === f.red);
    if (!spec || !spots.length) continue;
    const fm = new THREE.InstancedMesh(spec.geo, spec.mat, spots.length);
    spots.forEach((f, idx) => {
      const i = f.i;
      const r = Math.sqrt(hash2(i * 1.7, i * 2.9)) * (size / 2 - 2);
      const a = hash2(i * 3.3, i * 4.1) * Math.PI * 2;
      const x = Math.cos(a) * r, z = Math.sin(a) * r;
      const s = (0.9 + hash2(i * 6.1, i * 3.3) * 0.6) * spec.scale;
      e.set(0, hash2(i * 9.1, i * 8.3) * Math.PI, 0);
      q.setFromEuler(e);
      v.set(x, heightAt(layout, x, z), z);
      sv.set(s, s, s);
      m.compose(v, q, sv);
      fm.setMatrixAt(idx, m);
    });
    fm.instanceMatrix.needsUpdate = true;
    g.add(fm);
  }
  return g;
}

/* ---------- ground detail: shoreline pebbles + forest debris ---------- */

/** Deterministic secondary scatter: pebbles ringing every pond/river bank, and
 *  fallen logs / stumps on wooded floors. Never placed inside a blocked zone. */
function buildDetails(layout: SceneLayout, palette: Record<string, string>): THREE.Group {
  const g = new THREE.Group();
  const size = (layout.terrain?.size ?? 40) / 2 - 2;
  const place = (kind: "rock" | "stump" | "logs", x: number, z: number, scale: number, seed: number) => {
    const y = heightAt(layout, x, z);
    const kit = kitInstance(kind, seed);
    if (kit) {
      kit.position.set(x, y, z);
      kit.rotation.y = hash2(seed * 0.7, seed * 1.9) * Math.PI * 2;
      kit.scale.setScalar(scale);
      g.add(kit);
    } else {
      g.add(buildProp(kind, x, z, scale, palette, 0, y));
    }
  };
  let n = 0;
  for (const w of layout.water ?? []) {
    const steps = Math.min(16, Math.max(6, Math.round((w.w + w.d) / 1.6)));
    for (let k = 0; k < steps; ++k) {
      const a = ((k + hash2(k * 1.9, w.x + w.z) * 0.7) / steps) * Math.PI * 2;
      const c = Math.abs(Math.cos(a)) || 1e-4, s = Math.abs(Math.sin(a)) || 1e-4;
      const r = Math.min(w.w / 2 / c, w.d / 2 / s) + 1.2 + hash2(k * 3.1, w.z) * 0.6;
      const x = w.x + Math.cos(a) * r, z = w.z + Math.sin(a) * r;
      if (Math.abs(x) > size || Math.abs(z) > size) continue;
      if (zoneBlocked(layout, x, z) || heightAt(layout, x, z) < WATER_LEVEL) continue;
      if (hash2(k * 5.7 + w.x, w.z) < 0.35) continue;
      place("rock", x, z, 0.28 + hash2(k * 2.3, w.x) * 0.22, 1000 + n * 7 + k);
      ++n;
    }
  }
  const style = inferStyle(layout);
  if (style === "forest" || style === "autumn" || style === "snow") {
    const want = style === "forest" ? 6 : 4;
    let placed = 0;
    for (let i = 0; placed < want && i < want * 12; ++i) {
      const r = 3 + hash2(i * 4.3, 17) * (size - 3);
      const a = hash2(i * 6.1, 29) * Math.PI * 2;
      const x = Math.cos(a) * r, z = Math.sin(a) * r;
      if (zoneBlocked(layout, x, z) || heightAt(layout, x, z) < -0.2) continue;
      if (hash2(i * 8.2, 3) > 0.5) place("logs", x, z, 0.9, 2000 + i);
      else place("stump", x, z, 0.8 + hash2(i, 5) * 0.4, 3000 + i);
      ++placed;
    }
  }
  return g;
}

/* ---------- style palettes ---------- */

/** Single source of style palettes. gufeng uses the builder's default palette
 *  (red columns / green roofs) — hence no override. */
const STYLE_PALETTES: Partial<Record<StylePreset, Record<string, string>>> = {
  pastoral: {
    base: "#e2d6ba", wall: "#f5ecd7", roof: "#b5773a", leaf: "#7ab54f", leaf2: "#a4cf5e",
    trunk: "#8a6a3a", frame: "#6a4a2a", rock: "#9a948a", stone: "#c2b49a",
  },
  forest: {
    base: "#c8d6b8", wall: "#eee4cf", roof: "#3a5a40", leaf: "#4a8a3f", leaf2: "#5f9e4a",
    trunk: "#5a4028", frame: "#3a2c1e", rock: "#7d8188", stone: "#a8a396",
  },
  snow: {
    base: "#cfd8e3", wall: "#e8eef4", roof: "#3f5870", leaf: "#3f6b52", leaf2: "#5a8a68",
    trunk: "#4a3826", frame: "#3a2c1e", rock: "#b8c4d4", stone: "#aeb6c2",
  },
  jiangnan: {
    base: "#cfd9b0", wall: "#f1ebdc", roof: "#4a4f57", leaf: "#6fa35a", leaf2: "#8fbc6a",
    trunk: "#6b5238", frame: "#4a3626", rock: "#8b8d88", stone: "#b3ada0", bamboo: "#8cb068",
  },
  autumn: {
    base: "#c9b47a", wall: "#efe3c8", roof: "#8a4a2a", leaf: "#d9822b", leaf2: "#c2452a",
    trunk: "#5a3d26", frame: "#4a3220", rock: "#8a7f72", stone: "#b8ab92", bamboo: "#b0a060",
  },
};

/** Pre-style-field layouts (old localStorage scenes) infer style from groundColor. */
const LEGACY_GROUND_STYLE: [string, StylePreset][] = [
  ["#f0f4f8", "snow"],
  ["#e8d9b5", "pastoral"],
  ["#c8d6b8", "forest"],
  ["#9bc98a", "gufeng"],
];

export function inferStyle(layout: SceneLayout): StylePreset {
  if (layout.style) return layout.style;
  const gc = (layout.groundColor ?? "").toLowerCase();
  for (const [hex, style] of LEGACY_GROUND_STYLE) if (gc === hex) return style;
  return "gufeng"; // falls back to the default palette
}

function paletteFromStyle(layout: SceneLayout): Record<string, string> {
  return STYLE_PALETTES[inferStyle(layout)] ?? {};
}

/* ---------- main builder ---------- */

export function buildStylizedScene(layout: SceneLayout): THREE.Group {
  const g = new THREE.Group();
  const atmo = TIME[layout.timeOfDay ?? "day"];
  const palette: Record<string, string> = {
    base: "#d9d4c8",
    wall: "#f2ead9",
    column: "#8e2b23",
    frame: "#5a3a26",
    roof: "#4a7a52",
    leaf: "#6db56a",
    leaf2: "#8ecf7a",
    bamboo: "#9bbf6a",
    trunk: "#7a5233",
    rock: "#8d9199",
    stone: "#b9b1a0",
    gold: "#c8a44d",
    ...paletteFromStyle(layout),
  };
  g.add(buildSky(atmo));
  g.add(buildTerrain(layout));
  for (const w of layout.water ?? []) g.add(buildWater(w, atmo));
  for (const p of layout.paths ?? []) g.add(buildPathSlabs(p, palette, layout));
  const snow = inferStyle(layout) === "snow";
  for (const b of layout.buildings) {
    // sit at the lowest ground point of the footprint — never floats on slopes
    const y = groundLevelForFootprint(layout, b.x, b.z, 1.9 * (b.scale ?? 1), 1.6 * (b.scale ?? 1));
    // kit (authored CC0 GLB) first, procedural craft as fallback
    const kit = b.kind === "pavilion" || b.kind === "tower" ? null : kitInstance(b.kind, b.x * 7 + b.z * 13, snow);
    if (kit) {
      kit.position.set(b.x, y, b.z);
      kit.rotation.y = b.rot ?? 0;
      kit.scale.setScalar(b.scale ?? 1);
      g.add(kit);
    } else if (b.kind === "pavilion") {
      g.add(buildPavilionHex(b.x, b.z, b.rot ?? 0, b.scale ?? 1, palette, y));
    } else if (b.kind === "tower") {
      g.add(buildStoneTower(b.x, b.z, b.rot ?? 0, b.scale ?? 1, palette, atmo.glow, y));
    } else {
      g.add(buildCottage(b.x, b.z, b.rot ?? 0, b.scale ?? 1, palette, atmo.glow, y));
    }
  }
  // kit trees ship fixed green foliage, so autumn scenes use the tinted procedural tree
  const tintedTrees = inferStyle(layout) === "autumn";
  for (const tr of layout.trees) {
    // sit on the lowest point of the root footprint so trees don't float/ sink on slopes
    const ty = groundLevelForFootprint(layout, tr.x, tr.z, 0.35 * (tr.scale ?? 1), 0.35 * (tr.scale ?? 1));
    const kit = tr.kind === "bamboo" || tintedTrees ? null : kitInstance(tr.kind, tr.x * 7 + tr.z * 13);
    if (kit) {
      kit.position.set(tr.x, ty, tr.z);
      kit.rotation.y = hash2(tr.x * 3.3, tr.z * 7.7) * Math.PI * 2;
      kit.scale.setScalar(tr.scale ?? 1);
      g.add(kit);
    } else {
      g.add(buildTree(tr.kind, tr.x, tr.z, tr.scale ?? 1, palette, ty));
    }
  }
  for (const pr of layout.props ?? []) {
    // bridges span water: their base sits at the waterline (not the lakebed),
    // so the deck stays above water and the piers touch the surface
    let py: number;
    if (pr.kind === "bridge") {
      const overWater = (layout.water ?? []).some(
        (w) => Math.hypot(pr.x - w.x, pr.z - w.z) < Math.max(w.w, w.d) * 0.6,
      );
      py = overWater ? WATER_LEVEL : heightAt(layout, pr.x, pr.z);
    } else {
      py = groundLevelForFootprint(layout, pr.x, pr.z, 0.4 * (pr.scale ?? 1), 0.4 * (pr.scale ?? 1));
    }
    const kit = pr.kind === "bridge" ? null : kitInstance(pr.kind, pr.x * 5 + pr.z * 11);
    if (kit) {
      kit.position.set(pr.x, py, pr.z);
      kit.rotation.y = hash2(pr.x * 9.1, pr.z * 4.3) * Math.PI * 2;
      kit.scale.setScalar(pr.scale ?? 1);
      g.add(kit);
    } else {
      g.add(buildProp(pr.kind, pr.x, pr.z, pr.scale ?? 1, palette, atmo.glow, py));
    }
  }
  g.add(buildDetails(layout, palette));
  const grass = buildGrass(layout, palette);
  if (grass) g.add(grass);
  g.add(new THREE.HemisphereLight(atmo.hemiSky, atmo.hemiGround, atmo.hemiIntensity));
  return g;
}

/* ---------- grove expansion (authoring sugar -> explicit trees) ---------- */

/** Deterministically scatter `count` trees inside a grove circle, skipping
 *  blocked zones (buildings/paths/water) and neighbors — same seeded-hash
 *  approach as resampleTrees, no Math.random. */
export function expandGrove(layout: SceneLayout, grove: GroveSpec): TreeSpot[] {
  const out: TreeSpot[] = [];
  const radius = clamp(grove.radius, 1.5, 14);
  const count = Math.round(clamp(grove.count, 2, 60));
  let i = 0;
  while (out.length < count && i < count * 40) {
    const r = radius * Math.sqrt(hash2(grove.cx + i * 2.13, grove.cz + i * 3.71));
    const a = hash2(i * 5.9 + grove.cz, i * 1.3 + grove.cx) * Math.PI * 2;
    const x = grove.cx + Math.cos(a) * r;
    const z = grove.cz + Math.sin(a) * r;
    if (zoneBlocked(layout, x, z)) { ++i; continue; }
    if (out.some((t) => Math.hypot(t.x - x, t.z - z) < 1.4)) { ++i; continue; }
    out.push({
      kind: grove.kind,
      x: Math.round(x * 10) / 10,
      z: Math.round(z * 10) / 10,
      scale: r2((grove.scale ?? 1) * (0.85 + hash2(i * 4.4 + grove.cx, i * 9.9 + grove.cz) * 0.45)),
    });
    ++i;
  }
  return out;
}

/* ---------- per-object editing ops (id-addressed, immutable) ---------- */

export type SceneObjectOp =
  | { op: "object_add"; type: "building" | "tree" | "prop" | "water" | "path" | "model"; spec: Record<string, unknown> }
  | { op: "object_move"; id: string; x?: number; z?: number }
  | { op: "object_remove"; id: string };

/** Next free id for a prefix: b12 after b1..b11. Keeps existing ids stable. */
function nextId(arr: { id?: string }[], prefix: string): string {
  let max = 0;
  for (const it of arr) {
    const m = it.id?.match(new RegExp(`^${prefix}(\\d+)$`));
    if (m) max = Math.max(max, parseInt(m[1], 10));
  }
  return `${prefix}${max + 1}`;
}

const r2 = (v: number) => Math.round(v * 100) / 100;

/** LLMs love degrees; the contract says radians — anything beyond ±2π is degrees. */
export const normRot = (v: number) => {
  const rot = Math.abs(v) > Math.PI * 2 ? (v * Math.PI) / 180 : v;
  return r2(clamp(rot, -Math.PI, Math.PI));
};

/** Apply one id-addressed object op. Returns a NEW layout, or null when the op
 *  matched nothing (unknown id / no usable fields) so the caller can report. */
export function applyObjectOp(layout: SceneLayout, o: SceneObjectOp): SceneLayout | null {
  const bound = (layout.terrain?.size ?? 40) / 2 - 2.5;
  if (o.op === "object_move") {
    if (o.x === undefined && o.z === undefined) return null;
    let hit = false;
    const move = <T extends { id?: string; x: number; z: number }>(arr: T[]): T[] =>
      arr.map((it) => {
        if (it.id !== o.id) return it;
        hit = true;
        return {
          ...it,
          x: o.x !== undefined ? r2(clamp(o.x, -bound, bound)) : it.x,
          z: o.z !== undefined ? r2(clamp(o.z, -bound, bound)) : it.z,
        };
      });
    const next: SceneLayout = {
      ...layout,
      buildings: move(layout.buildings),
      trees: move(layout.trees),
      props: move(layout.props ?? []),
      water: move(layout.water ?? []),
      models: move(layout.models ?? []),
    };
    return hit ? next : null;
  }
  if (o.op === "object_remove") {
    const before = layout.buildings.length + layout.trees.length +
      (layout.props?.length ?? 0) + (layout.water?.length ?? 0) + (layout.models?.length ?? 0);
    const next: SceneLayout = {
      ...layout,
      buildings: layout.buildings.filter((b) => b.id !== o.id),
      trees: layout.trees.filter((t) => t.id !== o.id),
      props: (layout.props ?? []).filter((p) => p.id !== o.id),
      water: (layout.water ?? []).filter((w) => w.id !== o.id),
      models: (layout.models ?? []).filter((m) => m.id !== o.id),
    };
    const after = next.buildings.length + next.trees.length +
      (next.props?.length ?? 0) + (next.water?.length ?? 0) + (next.models?.length ?? 0);
    return after < before ? next : null;
  }
  // object_add — spec fields are untrusted (LLM output), validated inline
  const num = (v: unknown, def: number) => (typeof v === "number" && Number.isFinite(v) ? v : def);
  const pos = (defZ = -6): { x: number; z: number } => ({
    x: r2(clamp(num(o.spec.x, 0), -bound, bound)),
    z: r2(clamp(num(o.spec.z, defZ), -bound, bound)),
  });
  if (o.type === "building") {
    const p = pos();
    return {
      ...layout,
      buildings: [...layout.buildings, {
        id: nextId(layout.buildings, "b"),
        kind: ["pavilion", "windmill", "watermill", "tower"].includes(String(o.spec.kind))
          ? (o.spec.kind as BuildingKind)
          : "cottage",
        ...p,
        rot: normRot(num(o.spec.rot, 0)),
        scale: r2(clamp(num(o.spec.scale, 1), 0.4, 3)),
      }],
    };
  }
  if (o.type === "tree") {
    const kind = o.spec.kind === "bamboo" ? "bamboo" : o.spec.kind === "pine" ? "pine" : "round";
    const p = pos();
    return {
      ...layout,
      trees: [...layout.trees, {
        id: nextId(layout.trees, "t"), kind, ...p,
        scale: r2(clamp(num(o.spec.scale, 1), 0.4, 2.5)),
      }],
    };
  }
  if (o.type === "prop") {
    const kind = ["lantern", "rock", "fence", "bridge", "tent", "stall", "banner", "logs", "stump", "fountain"].includes(String(o.spec.kind))
      ? (o.spec.kind as PropKind)
      : "rock";
    const p = pos();
    return {
      ...layout,
      props: [...(layout.props ?? []), {
        id: nextId(layout.props ?? [], "p"), kind, ...p,
        scale: r2(clamp(num(o.spec.scale, 1), 0.3, 3)),
      }],
    };
  }
  if (o.type === "water") {
    const w = r2(clamp(num(o.spec.w, 8), 2, 26));
    const d = r2(clamp(num(o.spec.d, 6), 2, 26));
    const spot = o.spec.x !== undefined || o.spec.z !== undefined
      ? pos(4) : findWaterSpot(layout, w, d);
    const next = { ...layout, water: [...(layout.water ?? []), { id: nextId(layout.water ?? [], "w"), ...spot, w, d }] };
    // trees standing inside the new pond would sink — drop them
    next.trees = layout.trees.filter(
      (t) => !next.water!.some((ww) => waterEdgeDist(ww, t.x, t.z) < 0.3),
    );
    return next;
  }
  if (o.type === "path") {
    const w = r2(clamp(num(o.spec.w, 1.6), 0.8, 20));
    const d = r2(clamp(num(o.spec.d, 8), 0.8, 24));
    const p = pos();
    return { ...layout, paths: [...(layout.paths ?? []), { id: nextId(layout.paths ?? [], "pa"), ...p, w, d }] };
  }
  if (o.type === "model") {
    const jobId = typeof o.spec.jobId === "string" ? o.spec.jobId.trim() : "";
    if (!jobId) return null;
    const p = pos();
    return {
      ...layout,
      models: [...(layout.models ?? []), {
        id: nextId(layout.models ?? [], "m"), jobId, ...p,
        rot: normRot(num(o.spec.rot, 0)),
        targetSize: r2(clamp(num(o.spec.targetSize, 3), 0.5, 12)),
      }],
    };
  }
  return null;
}

/** Find an open spot for a water rect: spiral out from the scene center,
 *  skipping building yards, paths and existing water. Deterministic. */
export function findWaterSpot(layout: SceneLayout, w: number, d: number): { x: number; z: number } {
  const half = (layout.terrain?.size ?? 40) / 2;
  const clampHalf = Math.max(1, Math.min(w, d) / 2);
  const clampTo = (v: number) => clamp(v, -half + clampHalf, half - clampHalf);
  for (let r = 0; r <= half - 3; r += 2) {
    const steps = r === 0 ? 1 : 10;
    for (let s = 0; s < steps; ++s) {
      const a = (s / steps) * Math.PI * 2 + r * 0.5;
      const x = clampTo(Math.cos(a) * r);
      const z = clampTo(Math.sin(a) * r + (r === 0 ? half * 0.3 : 0));
      const okBuildings = layout.buildings.every((b) => Math.hypot(x - b.x, z - b.z) > Math.max(w, d) / 2 + 3.5);
      const okPaths = (layout.paths ?? []).every((p) => pathEdgeDist(p, x, z) > Math.max(w, d) / 2 + 1);
      const okWater = (layout.water ?? []).every((ww) =>
        Math.abs(x - ww.x) > (w + ww.w) / 2 + 0.5 || Math.abs(z - ww.z) > (d + ww.d) / 2 + 0.5);
      if (okBuildings && okPaths && okWater) return { x: r2(x), z: r2(z) };
    }
  }
  // scene is crowded — overlap the least bad offset (historical behavior spot)
  return { x: -7 + ((layout.water?.length ?? 0) % 3) * 1.2, z: 4 };
}

/* ---------- prompt-driven patches ---------- */

export interface WaterPatch {
  action: "add" | "remove" | "bigger" | "smaller";
  w?: number;
  d?: number;
}

export interface LayoutPatch {
  hills?: number;
  roughness?: number;
  groundColor?: string;
  timeOfDay?: TimeOfDay;
  fog?: number;
  water?: WaterPatch;
  treeDensity?: number;
}

const TIME_KEYS: TimeOfDay[] = ["dawn", "day", "dusk", "night"];

function clamp(v: number, lo: number, hi: number): number {
  return Math.min(hi, Math.max(lo, v));
}

/** Deterministically resample the tree list up/down to target density. */
function resampleTrees(layout: SceneLayout, density: number): SceneLayout["trees"] {
  const cur = [...layout.trees];
  const target = Math.round(cur.length * clamp(density, 0.2, 2.5));
  if (target === cur.length) return cur;
  if (target < cur.length) return cur.slice(0, target);
  const out = [...cur];
  const size = (layout.terrain?.size ?? 40) / 2 - 3;
  const kind: TreeKind = inferStyle(layout) === "snow" ? "pine" : "round";
  for (let i = cur.length; out.length < target && i < cur.length + 400; ++i) {
    const r = 4 + hash2(i * 2.1, i * 3.7) * Math.max(2, size - 4);
    const a = hash2(i * 5.9, i * 1.3) * Math.PI * 2;
    const x = Math.cos(a) * r, z = Math.sin(a) * r;
    if (zoneBlocked(layout, x, z)) continue;
    if (out.some((t) => Math.hypot(t.x - x, t.z - z) < 1.6)) continue;
    out.push({
      kind: hash2(i * 7.7, i) > 0.4 ? kind : "pine",
      x: Math.round(x * 10) / 10,
      z: Math.round(z * 10) / 10,
      scale: 0.9 + hash2(i * 4.4, i * 9.9) * 0.5,
    });
  }
  return out;
}

/** Merge a prompt patch into a layout. Returns a NEW layout object (safe for React). */
export function patchLayout(layout: SceneLayout, patch: LayoutPatch): SceneLayout {
  const next: SceneLayout = { ...layout, terrain: { ...(layout.terrain ?? {}) } };
  if (patch.hills !== undefined) next.terrain!.hills = clamp(patch.hills, 0, 1.3);
  if (patch.roughness !== undefined) next.terrain!.roughness = clamp(patch.roughness, 0, 1);
  if (patch.groundColor && /^#[0-9a-fA-F]{6}$/.test(patch.groundColor)) next.groundColor = patch.groundColor;
  if (patch.timeOfDay && TIME_KEYS.includes(patch.timeOfDay)) next.timeOfDay = patch.timeOfDay;
  if (patch.fog !== undefined) next.fog = clamp(patch.fog, 0, 0.9);
  if (patch.water) {
    const ws = (layout.water ?? []).map((w) => ({ ...w }));
    if (patch.water.action === "add") {
      const w = clamp(patch.water.w ?? 8, 2, 26);
      const d = clamp(patch.water.d ?? 6, 2, 26);
      const spot = findWaterSpot(layout, w, d);
      ws.push({ id: nextId(ws, "w"), ...spot, w, d });
      // trees standing inside the new pond would sink — drop them
      next.trees = layout.trees.filter(
        (t) => !ws.some((ww) => waterEdgeDist(ww, t.x, t.z) < 0.3),
      );
    } else if (patch.water.action === "remove") {
      ws.length = 0;
    } else {
      const f = patch.water.action === "bigger" ? 1.5 : 0.67;
      for (const w of ws) { w.w *= f; w.d *= f; }
    }
    next.water = ws;
  }
  if (patch.treeDensity !== undefined) next.trees = resampleTrees(next, patch.treeDensity);
  return next;
}
