import * as THREE from "three";

/**
 * Procedural Chinese classical architecture generator.
 * Builds recognizable timber-frame palaces / pavilions / courtyard walls
 * from parameters. Every mesh is a plain primitive — deterministic, no AI
 * hallucination, exportable as GLB like any other placement.
 */

export interface ChineseArchParams {
  kind: "hall" | "pavilion" | "wall" | "gate";
  bays?: number;          // 开间数 (columns across the front)
  tiers?: number;         // 台基层数
  columnColor?: string;
  wallColor?: string;
  roofColor?: string;
  baseColor?: string;
}

const C = {
  columnRed: "#8e2b23",
  wallRed: "#9e3327",
  taiWhite: "#d9d4c8",
  roofGreen: "#3d5a45",
  roofDark: "#2c4237",
  ridgeGold: "#c8a44d",
  wood: "#5a3a26",
};

function boxMesh(w: number, h: number, d: number, x: number, y: number, z: number, color: string): THREE.Mesh {
  const m = new THREE.Mesh(
    new THREE.BoxGeometry(w, h, d),
    new THREE.MeshStandardMaterial({ color, roughness: 0.7, metalness: 0.05 }),
  );
  m.position.set(x, y, z);
  m.castShadow = true;
  m.receiveShadow = true;
  return m;
}

function cylMesh(r: number, h: number, x: number, y: number, z: number, color: string): THREE.Mesh {
  const m = new THREE.Mesh(
    new THREE.CylinderGeometry(r, r * 1.06, h, 16),
    new THREE.MeshStandardMaterial({ color, roughness: 0.45, metalness: 0.1 }),
  );
  m.position.set(x, y, z);
  m.castShadow = true;
  return m;
}

/** 庑殿顶: four-sided truncated pyramid (hip roof) with slight eave flare */
function hipRoof(w: number, d: number, h: number, y: number, color: string): THREE.Group {
  const g = new THREE.Group();
  const roof = new THREE.Mesh(
    new THREE.CylinderGeometry(w * 0.14, w * 0.62, h, 4, 1),
    new THREE.MeshStandardMaterial({ color, roughness: 0.8, metalness: 0.05 }),
  );
  roof.rotation.y = Math.PI / 4;
  roof.scale.set(d / w, 1, 1);
  roof.position.y = y + h / 2;
  roof.castShadow = true;
  g.add(roof);
  // 正脊 (main ridge)
  const ridgeLen = w * 0.34;
  g.add(boxMesh(ridgeLen, h * 0.16, d * 0.1, 0, y + h + h * 0.05, 0, C.ridgeGold));
  // 脊兽 (ridge beasts) — small spheres at ridge ends
  for (const sx of [-1, 1]) {
    const beast = new THREE.Mesh(
      new THREE.SphereGeometry(h * 0.1, 10, 10),
      new THREE.MeshStandardMaterial({ color: C.ridgeGold, roughness: 0.5 }),
    );
    beast.position.set((sx * ridgeLen) / 2, y + h + h * 0.08, 0);
    g.add(beast);
  }
  return g;
}

/** 亭子: hexagonal pavilion with pointed roof */
function buildPavilion(p: ChineseArchParams): THREE.Group {
  const g = new THREE.Group();
  const R = 1.6;
  // 台基
  g.add(boxMesh(R * 2.2, 0.35, R * 2.2, 0, 0.175, 0, p.baseColor ?? C.taiWhite));
  // 6 柱
  const colH = 2.2;
  for (let i = 0; i < 6; ++i) {
    const a = (i / 6) * Math.PI * 2;
    g.add(cylMesh(0.13, colH, Math.cos(a) * R, 0.35 + colH / 2, Math.sin(a) * R, p.columnColor ?? C.columnRed));
  }
  // 额枋 (ring beam)
  for (let i = 0; i < 6; ++i) {
    const a1 = (i / 6) * Math.PI * 2;
    const a2 = ((i + 1) / 6) * Math.PI * 2;
    const midA = (a1 + a2) / 2;
    const len = R; // chord approx
    const beam = boxMesh(len, 0.16, 0.14, Math.cos(midA) * R * 0.94, 0.35 + colH + 0.08, Math.sin(midA) * R * 0.94, C.wallRed);
    beam.rotation.y = -midA - Math.PI / 2;
    g.add(beam);
  }
  // 攒尖顶: hexagonal cone
  const roofH = 1.5;
  const roof = new THREE.Mesh(
    new THREE.ConeGeometry(R * 1.25, roofH, 6),
    new THREE.MeshStandardMaterial({ color: p.roofColor ?? C.roofGreen, roughness: 0.8 }),
  );
  roof.position.y = 0.35 + colH + 0.16 + roofH / 2;
  roof.castShadow = true;
  g.add(roof);
  // 宝顶 (finial)
  const finial = new THREE.Mesh(
    new THREE.SphereGeometry(0.16, 12, 12),
    new THREE.MeshStandardMaterial({ color: C.ridgeGold, roughness: 0.35, metalness: 0.6 }),
  );
  finial.position.y = 0.35 + colH + 0.16 + roofH + 0.1;
  g.add(finial);
  return g;
}

/** 殿堂: rectangular hall on tiered platform — the grand structure */
function buildHall(p: ChineseArchParams): THREE.Group {
  const g = new THREE.Group();
  const bays = p.bays ?? 5;
  const W = bays * 1.5;
  const D = 4.2;
  const tiers = p.tiers ?? 2;
  // 台基 (tiered white platform)
  let ty = 0;
  for (let t = 0; t < tiers; ++t) {
    const shrink = t * 0.5;
    g.add(boxMesh(W + 1.6 - shrink, 0.45, D + 1.4 - shrink, 0, ty + 0.225, 0, p.baseColor ?? C.taiWhite));
    ty += 0.45;
  }
  const floorY = ty;
  // 台阶 (front stairs)
  for (let st = 0; st < tiers * 2; ++st) {
    const w = 1.4 - st * 0.12;
    g.add(boxMesh(w, 0.45 / (tiers * 2), 0.5, 0, floorY - (st + 0.5) * (0.45 / (tiers * 2)), D / 2 + 0.8 - st * 0.28, p.baseColor ?? C.taiWhite));
  }
  // 柱廊 (red column colonnade)
  const colH = 2.6;
  const colZ = D / 2 - 0.4;
  const colXs: number[] = [];
  for (let i = 0; i <= bays; ++i) colXs.push(-W / 2 + (i * W) / bays);
  for (const x of colXs) {
    for (const z of [-colZ, colZ]) {
      g.add(cylMesh(0.16, colH, x, floorY + colH / 2, z, p.columnColor ?? C.columnRed));
    }
  }
  // 墙 (walls between some columns, back + half sides)
  const wallH = colH * 0.75;
  g.add(boxMesh(W, wallH, 0.18, 0, floorY + wallH / 2, -colZ, p.wallColor ?? C.wallRed));
  g.add(boxMesh(0.18, wallH, D - 0.8, -W / 2 + 0.09, floorY + wallH / 2, 0, p.wallColor ?? C.wallRed));
  g.add(boxMesh(0.18, wallH, D - 0.8, W / 2 - 0.09, floorY + wallH / 2, 0, p.wallColor ?? C.wallRed));
  // 额枋 (beams across column tops, front & back)
  for (const z of [-colZ, colZ]) {
    g.add(boxMesh(W + 0.3, 0.28, 0.22, 0, floorY + colH + 0.14, z, C.wood));
  }
  // 斗拱层 (dougong band — simplified bracket blocks)
  const bandY = floorY + colH + 0.4;
  for (const x of colXs) {
    for (const z of [-colZ, colZ]) {
      g.add(boxMesh(0.34, 0.26, 0.34, x, bandY, z, C.ridgeGold));
    }
  }
  // 屋顶:庑殿顶 hip roof
  const roofH = 1.7;
  g.add(hipRoof(W + 1.2, D + 1.0, roofH, bandY + 0.13, p.roofColor ?? C.roofGreen));
  // 匾额 (plaque) — gold board on front
  g.add(boxMesh(1.1, 0.42, 0.08, 0, floorY + colH - 0.3, colZ + 0.12, C.ridgeGold));
  return g;
}

/** 围墙 (courtyard wall with covered walkway top) */
function buildWall(p: ChineseArchParams): THREE.Group {
  const g = new THREE.Group();
  const L = 10;
  const H = 1.8;
  g.add(boxMesh(L, H, 0.3, 0, H / 2, 0, p.wallColor ?? C.wallRed));
  // 瓦顶 (small sloped cap)
  g.add(boxMesh(L + 0.3, 0.12, 0.55, 0, H + 0.06, 0, p.roofColor ?? C.roofDark));
  return g;
}

/** 场景组合: 提示词"古风建筑场景" → 主殿 + 双亭 + 围墙 */
export function buildChineseScene(p: ChineseArchParams): { kind: string; group: THREE.Group; offset: [number, number, number] }[] {
  const groups: { kind: string; group: THREE.Group; offset: [number, number, number] }[] = [];
  const hall = buildHall(p);
  hall.rotation.y = 0;
  groups.push({ kind: "hall", group: hall, offset: [0, 0, -2] });
  const pav1 = buildPavilion(p);
  groups.push({ kind: "pavilion", group: pav1, offset: [-6.5, 0, 1.5] });
  const pav2 = buildPavilion(p);
  groups.push({ kind: "pavilion", group: pav2, offset: [6.5, 0, 1.5] });
  const wallL = buildWall(p);
  wallL.rotation.y = Math.PI / 2;
  groups.push({ kind: "wall", group: wallL, offset: [-9, 0, 0] });
  const wallR = buildWall(p);
  wallR.rotation.y = Math.PI / 2;
  groups.push({ kind: "wall", group: wallR, offset: [9, 0, 0] });
  return groups;
}
