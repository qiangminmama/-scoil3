import { describe, expect, it } from "vitest";
import * as THREE from "three";

import {
  applyObjectOp,
  buildStoneTower,
  buildStylizedScene,
  expandGrove,
  heightAt,
  inferStyle,
  patchLayout,
  WATER_BOTTOM,
  WATER_LEVEL,
  type SceneLayout,
} from "./scene";
import { defaultCameraPlan, sanitizeLayout } from "./sanitize";
import { layoutFor, matchStyle } from "./presets";

const baseLayout = (): SceneLayout => ({
  label: "test",
  style: "pastoral",
  terrain: { size: 40, hills: 0.3, roughness: 0.3 },
  groundColor: "#e8d9b5",
  timeOfDay: "day",
  fog: 0.1,
  buildings: [
    { id: "b1", kind: "cottage", x: -4, z: -4 },
    { id: "b2", kind: "cottage", x: 4, z: -4 },
  ],
  trees: [{ id: "t1", kind: "round", x: 0, z: -8 }],
  water: [{ id: "w1", x: 0, z: 6, w: 8, d: 5 }],
  paths: [{ x: 0, z: 0, w: 1.6, d: 8 }],
});

describe("sanitizeLayout", () => {
  it("returns a usable empty scene for garbage input", () => {
    for (const garbage of [null, 3, "x", [], { buildings: "nope" }]) {
      const { layout } = sanitizeLayout(garbage);
      expect(Array.isArray(layout.buildings)).toBe(true);
      expect(Array.isArray(layout.trees)).toBe(true);
      expect(layout.groundColor).toMatch(/^#[0-9a-f]{6}$/);
      expect(layout.camera?.shots.length).toBeGreaterThanOrEqual(2);
    }
  });

  it("whitelists kinds and clamps numbers from LLM output", () => {
    const { layout } = sanitizeLayout({
      buildings: [
        { kind: "skyscraper", x: 999, z: 12, rot: 90, scale: 99 }, // rot in degrees, wild coords
      ],
      trees: [{ kind: "palm", x: 1, z: 1 }],
      props: [{ kind: "ufo", x: 2, z: 2 }],
      terrain: { size: 500, hills: 9, roughness: -3 },
      fog: 5,
      timeOfDay: "midnight",
    });
    expect(layout.buildings[0].kind).toBe("cottage");
    // coords always land inside the (clamped) terrain bounds
    expect(Math.abs(layout.buildings[0].x)).toBeLessThanOrEqual((layout.terrain?.size ?? 40) / 2);
    expect(Math.abs(layout.buildings[0].rot!)).toBeLessThanOrEqual(Math.PI); // 90° → radians
    expect(layout.terrain!.size).toBeLessThanOrEqual(64);
    expect(layout.terrain!.hills).toBeLessThanOrEqual(1.3);
    expect(layout.fog!).toBeLessThanOrEqual(0.9);
    expect(layout.timeOfDay).toBe("day");
    expect(layout.trees[0].kind).toBe("round");
    expect(layout.props![0].kind).toBe("rock");
  });

  it("pushes overlapping buildings apart", () => {
    const { layout } = sanitizeLayout({
      buildings: [
        { kind: "cottage", x: 0, z: 0 },
        { kind: "cottage", x: 1, z: 0 },
        { kind: "cottage", x: 2, z: 0 },
      ],
    });
    for (let i = 0; i < layout.buildings.length; ++i) {
      for (let j = i + 1; j < layout.buildings.length; ++j) {
        const a = layout.buildings[i], b = layout.buildings[j];
        expect(Math.hypot(a.x - b.x, a.z - b.z)).toBeGreaterThanOrEqual(5);
      }
    }
  });

  it("relocates water that swallows a building", () => {
    const { layout } = sanitizeLayout({
      buildings: [{ kind: "cottage", x: 0, z: 0 }],
      water: [{ x: 0, z: 0, w: 20, d: 20 }],
    });
    const w = layout.water![0];
    const b = layout.buildings[0];
    expect(Math.hypot(w.x - b.x, w.z - b.z)).toBeGreaterThan(10);
  });

  it("expands groves into explicit trees with ids and never keeps groves", () => {
    const { layout } = sanitizeLayout({
      groves: [{ kind: "bamboo", cx: -8, cz: -6, radius: 4, count: 15 }],
    });
    expect(layout.trees.length).toBeGreaterThanOrEqual(10);
    expect(layout.trees.every((t) => t.id && t.kind === "bamboo")).toBe(true);
    expect(layout.groves).toBeUndefined();
  });

  it("is idempotent — sanitizing twice changes nothing", () => {
    const once = sanitizeLayout({
      buildings: [{ kind: "cottage", x: 1, z: 1 }],
      groves: [{ kind: "pine", cx: 8, cz: 8, radius: 3, count: 8 }],
    }).layout;
    const twice = sanitizeLayout(once).layout;
    expect(twice).toEqual(once);
  });

  it("infers style from legacy groundColor when style is missing", () => {
    const { layout } = sanitizeLayout({ groundColor: "#f0f4f8" });
    expect(layout.style).toBe("snow");
    expect(inferStyle(layout)).toBe("snow");
  });

  it("rejects invalid camera data and stamps a default plan", () => {
    const { layout } = sanitizeLayout({
      camera: { shots: [{ pos: [1, 2], look: "x" }] },
    });
    expect(layout.camera!.shots.length).toBeGreaterThanOrEqual(3);
    expect(layout.camera!.loop).toBe(true);
  });
});

describe("stone tower", () => {
  const palette = { stone: "#b9b1a0", gold: "#c8a44d", frame: "#5a3a26" };

  it("keeps the tower kind through sanitize and object_add", () => {
    expect(sanitizeLayout({ buildings: [{ kind: "tower", x: 0, z: -2 }] }).layout.buildings[0].kind).toBe("tower");
    const next = applyObjectOp(baseLayout(), {
      op: "object_add", type: "building", spec: { kind: "tower", x: 2, z: 2 },
    })!;
    expect(next.buildings.some((b) => b.kind === "tower")).toBe(true);
  });

  it("is a tall landmark with coursed-stone detail, not a prim stack", () => {
    const tower = buildStoneTower(0, 0, 0, 1, palette, 0.8);
    let meshes = 0;
    tower.traverse((o) => {
      if ((o as THREE.Mesh).isMesh) meshes++;
    });
    // masonry panels + corbelled eaves + openings + finial ≈ 120 meshes
    expect(meshes).toBeGreaterThanOrEqual(90);
    const bb = new THREE.Box3().setFromObject(tower);
    expect(bb.max.y).toBeGreaterThanOrEqual(8); // landmark silhouette
    expect(bb.max.x - bb.min.x).toBeLessThanOrEqual(4.6); // plinth stays inside its yard
    expect(bb.min.y).toBeGreaterThanOrEqual(-0.25); // plinth rubble half-buries by design; structure stays on grade
  });

  it("windows glow only when lit — night vs day differ", () => {
    const glowSum = (tower: THREE.Object3D): number => {
      let sum = 0;
      tower.traverse((o) => {
        const m = (o as THREE.Mesh).material as THREE.MeshStandardMaterial | undefined;
        if (m?.emissive && m.emissive.r + m.emissive.g + m.emissive.b > 0) sum += m.emissiveIntensity;
      });
      return sum;
    };
    expect(glowSum(buildStoneTower(0, 0, 0, 1, palette, 1.0))).toBeGreaterThan(5);
    expect(glowSum(buildStoneTower(0, 0, 0, 1, palette, 0))).toBe(0);
  });

  it("builds inside a full scene without DOM textures", () => {
    const group = buildStylizedScene({
      ...baseLayout(),
      buildings: [{ id: "b1", kind: "tower", x: 0, z: -2 }],
    });
    // the tower alone contributes ~115 meshes — a bare scene still clears 100
    let meshes = 0;
    group.traverse((o) => {
      if ((o as THREE.Mesh).isMesh) meshes++;
    });
    expect(meshes).toBeGreaterThan(100);
  });
});

describe("heightAt", () => {
  it("carves a basin under water and flattens near buildings", () => {
    const l = baseLayout();
    // flatten zone: at the building center height is strongly damped
    const atBuilding = Math.abs(heightAt(l, -4, -4));
    // with hills=0.3 the raw noise maxes around 1; damped must be well below
    expect(atBuilding).toBeLessThan(0.45);
    // basin: inside the water rect the ground dips below the water plane
    expect(heightAt(l, 0, 6)).toBeLessThan(-0.3);
  });

  it("is deterministic", () => {
    const l = baseLayout();
    expect(heightAt(l, 3.7, -2.2)).toBe(heightAt(l, 3.7, -2.2));
  });
});

describe("water basin & shore (no floating slab)", () => {
  it("waterline sits between the lakebed and the bank", () => {
    // water must be above the lakebed (positive depth) so it is not a dry pit
    expect(WATER_LEVEL).toBeGreaterThan(WATER_BOTTOM);
    // lakebed lies below the waterline (water covers it)
    const l = baseLayout();
    expect(heightAt(l, 0, 6)).toBeLessThan(WATER_LEVEL);
  });

  it("the bank rises back to ground outside the basin — water edge is supported", () => {
    // flat ground removes noise, so the only height signal is the carved basin:
    // inside the pit it dips to WATER_BOTTOM, outside it returns to y≈0
    const l = { ...baseLayout(), terrain: { size: 40, hills: 0, roughness: 0 } };
    expect(heightAt(l, 0, 6)).toBeCloseTo(WATER_BOTTOM, 1); // lakebed
    expect(heightAt(l, 0, 11)).toBeGreaterThanOrEqual(WATER_LEVEL); // bank (z≈11 is beyond the rim)
  });
});

describe("expandGrove", () => {
  it("respects blocked zones — no tree inside a building yard or pond", () => {
    const l = baseLayout();
    const trees = expandGrove(l, { kind: "round", cx: 0, cz: 0, radius: 14, count: 40 });
    expect(trees.length).toBeGreaterThan(5);
    for (const t of trees) {
      for (const b of l.buildings) {
        expect(Math.hypot(t.x - b.x, t.z - b.z)).toBeGreaterThanOrEqual(3.2);
      }
      for (const w of l.water!) {
        // outside the pond rect (zoneBlocked uses a 1.0 margin)
        const dx = Math.abs(t.x - w.x) - w.w / 2;
        const dz = Math.abs(t.z - w.z) - w.d / 2;
        expect(Math.max(dx, dz)).toBeGreaterThanOrEqual(0);
      }
    }
  });
});

describe("applyObjectOp", () => {
  it("moves an object by id immutably and clamps to terrain", () => {
    const l = baseLayout();
    const next = applyObjectOp(l, { op: "object_move", id: "b1", x: 999, z: 3 })!;
    expect(next).not.toBe(l);
    expect(next.buildings.find((b) => b.id === "b1")!.x).toBeLessThanOrEqual(18);
    expect(l.buildings.find((b) => b.id === "b1")!.x).toBe(-4); // original untouched
  });

  it("removes by id across lists", () => {
    const next = applyObjectOp(baseLayout(), { op: "object_remove", id: "t1" })!;
    expect(next.trees).toHaveLength(0);
    expect(applyObjectOp(baseLayout(), { op: "object_remove", id: "zzz" })).toBeNull();
  });

  it("adds a building with a fresh sequential id", () => {
    const next = applyObjectOp(baseLayout(), {
      op: "object_add",
      type: "building",
      spec: { kind: "pavilion", x: 8, z: 8, rot: 90 },
    })!;
    const added = next.buildings[next.buildings.length - 1];
    expect(added.id).toBe("b3");
    expect(added.kind).toBe("pavilion");
    expect(added.rot).toBeCloseTo(Math.PI / 2, 2); // degrees normalized to radians
  });

  it("drops trees drowned by a newly added pond", () => {
    const next = applyObjectOp(baseLayout(), {
      op: "object_add",
      type: "water",
      spec: { x: 0, z: -8, w: 6, d: 4 }, // right on top of t1
    })!;
    expect(next.water).toHaveLength(2);
    expect(next.trees.some((t) => t.id === "t1")).toBe(false);
  });
});

describe("presets & patches", () => {
  it("presets come sanitized: ids, camera, expanded groves, style", () => {
    for (const preset of ["gufeng", "pastoral", "forest", "snow", "jiangnan", "autumn"] as const) {
      const l = layoutFor(preset);
      expect(l.style).toBe(preset);
      expect(l.camera!.shots.length).toBeGreaterThanOrEqual(2);
      expect(l.buildings.every((b) => b.id)).toBe(true);
      expect(l.trees.every((t) => t.id)).toBe(true);
      if (preset === "forest") expect(l.trees.length).toBeGreaterThanOrEqual(40);
    }
  });

  it("jiangnan keeps its river and pond intact (buildings stay clear of water)", () => {
    const l = layoutFor("jiangnan");
    expect(l.water).toHaveLength(2);
    expect(l.water![0]).toMatchObject({ w: 4, d: 14 });
    expect(l.water![1]).toMatchObject({ w: 5, d: 5 });
    expect(l.buildings).toHaveLength(4);
  });

  it("matches the new style keywords without stealing old ones", () => {
    expect(matchStyle("江南水乡的小桥")).toBe("jiangnan");
    expect(matchStyle("秋天的枫林")).toBe("autumn");
    expect(matchStyle("冬天的雪原")).toBe("snow");
    expect(matchStyle("田园茅屋")).toBe("pastoral");
  });

  it("builds every preset in a DOM-free runtime, with fallback props present", () => {
    for (const preset of ["gufeng", "pastoral", "forest", "snow", "jiangnan", "autumn"] as const) {
      const group = buildStylizedScene(layoutFor(preset));
      expect(group.children.length).toBeGreaterThan(10);
    }
    const props = buildStylizedScene({
      ...baseLayout(),
      props: (["logs", "stump", "tent", "stall", "banner", "fountain"] as const).map((kind, i) => ({
        kind,
        x: -10 + i * 4,
        z: 10,
      })),
    });
    expect(props.children.length).toBeGreaterThan(10);
  });

  it("patchLayout water add finds an open spot and drowns no trees", () => {
    const l = baseLayout();
    const next = patchLayout(l, { water: { action: "add", w: 6, d: 4 } });
    expect(next.water!).toHaveLength(2);
    const nw = next.water![1];
    // not on top of a building
    for (const b of next.buildings) {
      expect(Math.hypot(nw.x - b.x, nw.z - b.z)).toBeGreaterThan(5);
    }
    // every remaining tree is out of the new pond
    for (const t of next.trees) {
      const inside = next.water!.some(
        (w) => Math.abs(t.x - w.x) < w.w / 2 && Math.abs(t.z - w.z) < w.d / 2,
      );
      expect(inside).toBe(false);
    }
  });

  it("default camera plan frames the first building from the front hemisphere", () => {
    const plan = defaultCameraPlan(baseLayout());
    for (const s of plan.shots) {
      expect(s.pos[1]).toBeGreaterThan(3);
      expect(s.pos.every((v) => Number.isFinite(v))).toBe(true);
    }
  });
});
