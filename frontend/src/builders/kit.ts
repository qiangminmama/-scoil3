import * as THREE from "three";
import { GLTFLoader } from "three/examples/jsm/loaders/GLTFLoader.js";

/**
 * CC0 asset kits (Kenney — kenney.nl, public domain) served from data/kits by
 * the backend at /kits/<kit>/<model>.glb. Templates load once and are cloned
 * per instance; every scene builder falls back to procedural geometry until
 * (or if) the kits arrive, so scenes never depend on the kit being present.
 *
 * Scale factors below are derived from measured GLB bounding boxes so kit
 * objects match the procedural world's unit system (~1 unit = 1 m).
 */

type KitName = "nature" | "fantasy-town" | "holiday";

interface KitVariant {
  kit: KitName;
  file: string;
  scale: number;
}

const K = (kit: KitName, file: string, scale: number): KitVariant => ({ kit, file, scale });

/** kind → deterministic variant pool (picked by a position hash) */
const SPECS: Record<string, KitVariant[]> = {
  pine: [
    K("nature", "tree_pineRoundA", 2.7), K("nature", "tree_pineRoundB", 2.7),
    K("nature", "tree_pineRoundC", 2.9), K("nature", "tree_pineRoundD", 2.9),
    K("nature", "tree_pineRoundE", 2.8), K("nature", "tree_pineRoundF", 2.8),
    K("nature", "tree_pineDefaultA", 2.6), K("nature", "tree_pineDefaultB", 2.6),
  ],
  round: [
    K("nature", "tree_default", 2.5), K("nature", "tree_default_dark", 2.5),
    K("nature", "tree_oak", 2.7), K("nature", "tree_detailed", 2.6),
    K("nature", "tree_fat", 2.7),
  ],
  windmill: [K("fantasy-town", "windmill", 1.9)],
  watermill: [K("fantasy-town", "watermill", 1.8)],
  rock: [
    K("nature", "rock_smallA", 2.2), K("nature", "rock_smallC", 2.4),
    K("nature", "rock_smallE", 2.2), K("nature", "rock_smallF", 2.3),
    K("nature", "rock_smallH", 2.0), K("nature", "rock_largeD", 1.3),
  ],
  fence: [K("nature", "fence_simple", 2.6)],
  lantern: [K("fantasy-town", "lantern", 1.3)],
  tent: [K("nature", "tent_detailedClosed", 1.8)],
  stall: [K("fantasy-town", "stall", 1.8)],
  banner: [K("fantasy-town", "banner-red", 1.5)],
  logs: [K("nature", "log_stack", 1.8)],
  stump: [K("nature", "stump_round", 1.6)],
  fountain: [K("fantasy-town", "fountain-round", 1.8)],
};

/** unique kit files the loader pulls (SPECS + cabin pieces + scatter geos) */
const CABIN_PIECES: [KitName, string][] = [
  ["holiday", "cabin-corner"], ["holiday", "cabin-wall"], ["holiday", "cabin-window-b"],
  ["holiday", "cabin-doorway"], ["holiday", "cabin-roof-chimney"], ["holiday", "cabin-roof-snow"],
];

const SCATTER: [KitName, string][] = [
  ["nature", "grass_large"], ["nature", "flower_redA"], ["nature", "flower_yellowB"],
];

const templates = new Map<string, THREE.Group>();
let loadPromise: Promise<void> | null = null;

function uniqueFiles(): { kit: KitName; file: string }[] {
  const seen = new Map<string, { kit: KitName; file: string }>();
  for (const v of Object.values(SPECS).flat()) seen.set(v.file, { kit: v.kit, file: v.file });
  for (const [kit, file] of [...CABIN_PIECES, ...SCATTER]) seen.set(file, { kit, file });
  return [...seen.values()];
}

/** Kenney pieces ship with y=0 at ground and (for modular kits) baked slot
 *  offsets — so origins are TRUSTED, not recentered. We only lift pieces
 *  whose origin sits below ground (e.g. windmill pivots at its hub) and
 *  enable shadows. Slot pieces (walls/corners/fences) keep their offsets. */
function groundTemplate(src: THREE.Object3D): THREE.Group {
  const wrap = new THREE.Group();
  const box = new THREE.Box3().setFromObject(src);
  if (!box.isEmpty() && box.min.y < -0.2) {
    src.position.y -= box.min.y;
  }
  src.traverse((o) => {
    const m = o as THREE.Mesh;
    if (m.isMesh) {
      m.castShadow = true;
      m.receiveShadow = true;
    }
  });
  wrap.add(src);
  return wrap;
}

/** Load every kit file once. Failed files simply stay absent (procedural
 *  fallback covers them). Safe to call repeatedly. */
export function ensureKits(): Promise<void> {
  if (!loadPromise) {
    const loader = new GLTFLoader();
    loadPromise = Promise.all(
      uniqueFiles().map(
        ({ kit, file }) =>
          new Promise<void>((resolve) => {
            loader.load(
              `/kits/${kit}/${file}.glb`,
              (g) => {
                templates.set(file, groundTemplate(g.scene));
                resolve();
              },
              undefined,
              () => resolve(), // missing kit file → skip silently
            );
          }),
      ),
    ).then(() => undefined);
  }
  return loadPromise;
}

const hash01 = (seed: number): number => {
  const s = Math.sin(seed * 127.1 + 311.7) * 43758.5453;
  return s - Math.floor(s);
};

/** Deterministic variant pick from a numeric seed (e.g. x*7+z*13). */
export function kitInstance(kind: string, seed: number, snow = false): THREE.Group | null {
  if (kind === "cottage") return kitCabin(snow);
  const spec = SPECS[kind];
  if (!spec?.length) return null;
  const variant = spec[Math.floor(hash01(seed) * spec.length) % spec.length];
  const tpl = templates.get(variant.file);
  if (!tpl) return null;
  const g = new THREE.Group();
  const clone = tpl.clone(true);
  clone.scale.setScalar(variant.scale);
  g.add(clone);
  // standalone props sit centered on their spot (slot pieces only ever live
  // inside an assembly, never spawned directly)
  const box = new THREE.Box3().setFromObject(g);
  if (!box.isEmpty()) {
    const c = box.getCenter(new THREE.Vector3());
    clone.position.x -= c.x;
    clone.position.z -= c.z;
  }
  return g;
}

/** Kenney holiday-kit log cabin assembled from 1×1 tiles. Every tile carries
 *  its baked slot offset (walls sit on a cell edge, corner posts on corners),
 *  so pieces are only ROTATED into their slot — never translated. The roof
 *  pivots at eave height: place it on top of the 1-unit walls. Snow variant
 *  optional. Returns null until the holiday pieces have loaded. */
function kitCabin(snow: boolean): THREE.Group | null {
  const tpl = (f: string) => templates.get(f);
  const corner = tpl("cabin-corner");
  const wall = tpl("cabin-wall");
  const windowWall = tpl("cabin-window-b");
  const doorWall = tpl("cabin-doorway");
  const roof = tpl(snow ? "cabin-roof-snow" : "cabin-roof-chimney");
  if (!corner || !wall || !windowWall || !doorWall || !roof) return null;
  const g = new THREE.Group();
  const cell = new THREE.Group();
  const place = (src: THREE.Object3D, ry: number) => {
    const c = src.clone(true);
    c.rotation.y = ry;
    cell.add(c);
  };
  place(doorWall, 0);              // front: door (baked z ≈ +0.5)
  place(wall, Math.PI);            // back: plain log wall
  place(windowWall, Math.PI / 2);  // right: window
  place(windowWall, -Math.PI / 2); // left: window
  // corner post baked at front-left; rotations walk it around the 4 corners
  for (const ry of [0, Math.PI / 2, Math.PI, -Math.PI / 2]) place(corner, ry);
  const roofClone = roof.clone(true);
  roofClone.position.y = 1.0; // roof origin at eave level
  cell.add(roofClone);
  cell.scale.setScalar(2.7);
  g.add(cell);
  return g;
}

/** First mesh geometry+material of a loaded scatter model — reused directly
 *  in InstancedMesh for grass/flowers (one draw call for hundreds of tufts). */
export function kitScatterGeo(
  which: "grass" | "flowerRed" | "flowerYellow",
): { geo: THREE.BufferGeometry; mat: THREE.Material; scale: number } | null {
  const file = which === "grass" ? "grass_large" : which === "flowerRed" ? "flower_redA" : "flower_yellowB";
  const tpl = templates.get(file);
  if (!tpl) return null;
  let found: THREE.Mesh | undefined;
  tpl.traverse((o) => {
    const m = o as THREE.Mesh;
    if (!found && m.isMesh && m.geometry) found = m;
  });
  const mesh = found as THREE.Mesh | undefined;
  if (!mesh) return null;
  return { geo: mesh.geometry, mat: mesh.material as THREE.Material, scale: which === "grass" ? 2.2 : 2.4 };
}
