/// <reference types="vite/client" />

import { useEffect, useMemo, useRef, useState } from "react";
import { Canvas, useThree } from "@react-three/fiber";
import { OrbitControls } from "@react-three/drei";
import { useSearchParams } from "react-router-dom";
import * as THREE from "three";
import { GLTFLoader } from "three/examples/jsm/loaders/GLTFLoader.js";
import { SparkRenderer, SplatMesh } from "@sparkjsdev/spark";

/**
 * Local world viewer — self-hosted reconstructions (SDXL + DUSt3R / gsplat).
 * Assets come from /api/local-worlds; point clouds are parsed in the browser.
 */

interface LocalWorld {
  id: string;
  name: string;
  kind?: string;
  source?: string;
  note?: string;
  prompt?: string;
  promptEn?: string;
  promptZh?: string;
  mode?: string;
  quality?: "accepted" | "needs_review" | "unreviewed" | "rejected"
    | "ok" | "low" | "concept" | "fail";
  qualityReason?: string;
  gaussians?: number;
  points?: number;
  verts?: number;
  faces?: number;
  images?: number;
  alignLoss?: number;
  overlap?: number;
  consistencyPsnr?: number;
  holdoutPsnr?: number;
  vramPeakGB?: number;
  viewFiles?: string[];
  splat?: boolean;
  files: string[];
  /** Optional default camera position, in the normalised world frame (metres). */
  camera?: [number, number, number];
  target?: [number, number, number];
  elevation_grid?: [number, number];
  imagery?: { source: string | null; credit: string; pixels: [number, number] };
  pois?: MapPoint[];
}

type MapPoint = { name: string; osm_id: string | number; x: number; y: number; z: number; category?: string };

function MapPointFocus({ point }: { point: MapPoint | null }) {
  const { camera, controls } = useThree();
  const orbit = controls as unknown as { target: THREE.Vector3; update: () => void } | null;
  const overview = useRef<{ position: THREE.Vector3; target: THREE.Vector3 } | null>(null);
  useEffect(() => {
    if (!orbit) return;
    if (point) {
      overview.current ??= { position: camera.position.clone(), target: orbit.target.clone() };
      const direction = overview.current.position.clone().sub(overview.current.target).normalize();
      orbit.target.set(point.x, point.y + 5, point.z);
      camera.position.copy(orbit.target).addScaledVector(direction, 180);
    } else if (overview.current) {
      orbit.target.copy(overview.current.target);
      camera.position.copy(overview.current.position);
      overview.current = null;
    }
    orbit.update();
  }, [point, camera, orbit]);

  return point && (
    <mesh position={[point.x, point.y + 13, point.z]} rotation={[0, 0, Math.PI]}>
      <coneGeometry args={[4, 18, 16]} />
      <meshBasicMaterial color="#f9d487" />
    </mesh>
  );
}

const TYPES: Record<string, number> = {
  float: 4, float32: 4, double: 8, uchar: 1, uint8: 1, char: 1, int8: 1,
  short: 2, int16: 2, ushort: 2, uint16: 2, int: 4, int32: 4, uint: 4, uint32: 4,
};

const HEADER_END = new TextEncoder().encode("end_header\n");

function findHeaderEnd(bytes: Uint8Array) {
  for (let i = 0; i < Math.min(bytes.length, 200000); i++) {
    let ok = true;
    for (let j = 0; j < HEADER_END.length; j++) {
      if (bytes[i + j] !== HEADER_END[j]) { ok = false; break; }
    }
    if (ok) return i + HEADER_END.length;
  }
  return -1;
}

function parsePly(buffer: ArrayBuffer) {
  const bytes = new Uint8Array(buffer);
  const headerEnd = findHeaderEnd(bytes);
  if (headerEnd < 0) throw new Error("PLY 头缺少 end_header");

  const header = new TextDecoder().decode(bytes.subarray(0, headerEnd));
  const lines = header.split("\n").map((l) => l.trim()).filter(Boolean);
  const isAscii = lines.some((l) => l.startsWith("format ascii"));

  let count = 0;
  const props: { name: string; type: string }[] = [];
  for (const line of lines) {
    const parts = line.split(/\s+/);
    if (parts[0] === "element" && parts[1] === "vertex") count = parseInt(parts[2], 10);
    if (parts[0] === "property" && parts[1] !== "list") props.push({ name: parts[2], type: parts[1] });
  }

  const pos = new Float32Array(count * 3);
  const col = new Float32Array(count * 3);
  const SH_C0 = 0.28209479177387814;

  const nameIdx: Record<string, number> = {};
  props.forEach((p, i) => { nameIdx[p.name] = i; });
  const hasDc = "f_dc_0" in nameIdx;

  if (isAscii) {
    const text = new TextDecoder().decode(bytes.subarray(headerEnd));
    const rows = text.split("\n");
    let written = 0;
    for (const row of rows) {
      if (written >= count) break;
      const v = row.trim().split(/\s+/);
      if (v.length < props.length) continue;
      pos[written * 3] = parseFloat(v[nameIdx.x]);
      pos[written * 3 + 1] = parseFloat(v[nameIdx.y]);
      pos[written * 3 + 2] = parseFloat(v[nameIdx.z]);
      if ("red" in nameIdx) {
        col[written * 3] = parseInt(v[nameIdx.red], 10) / 255;
        col[written * 3 + 1] = parseInt(v[nameIdx.green], 10) / 255;
        col[written * 3 + 2] = parseInt(v[nameIdx.blue], 10) / 255;
      } else if (hasDc) {
        for (let c = 0; c < 3; c++) {
          const value = parseFloat(v[nameIdx[`f_dc_${c}`]]) * SH_C0 + 0.5;
          col[written * 3 + c] = Math.min(1, Math.max(0, value));
        }
      } else {
        col[written * 3] = col[written * 3 + 1] = col[written * 3 + 2] = 0.8;
      }
      written++;
    }
    return { count: written, pos, col };
  }

  const stride = props.reduce((s, p) => s + (TYPES[p.type] ?? 4), 0);
  const view = new DataView(buffer, headerEnd, count * stride);
  const offsets: Record<string, number> = {};
  let offset = 0;
  for (const p of props) { offsets[p.name] = offset; offset += TYPES[p.type] ?? 4; }

  for (let i = 0; i < count; i++) {
    const base = i * stride;
    pos[i * 3] = view.getFloat32(base + offsets.x, true);
    pos[i * 3 + 1] = view.getFloat32(base + offsets.y, true);
    pos[i * 3 + 2] = view.getFloat32(base + offsets.z, true);
    if (offsets.red !== undefined) {
      col[i * 3] = view.getUint8(base + offsets.red) / 255;
      col[i * 3 + 1] = view.getUint8(base + offsets.green) / 255;
      col[i * 3 + 2] = view.getUint8(base + offsets.blue) / 255;
    } else if (hasDc) {
      for (let c = 0; c < 3; c++) {
        const value = view.getFloat32(base + offsets[`f_dc_${c}`], true) * SH_C0 + 0.5;
        col[i * 3 + c] = Math.min(1, Math.max(0, value));
      }
    } else {
      col[i * 3] = col[i * 3 + 1] = col[i * 3 + 2] = 0.8;
    }
  }
  return { count, pos, col };
}

function PointCloud({
  url,
  onLoading,
  onStats,
}: {
  url: string;
  onLoading: (v: boolean) => void;
  onStats: (text: string) => void;
}) {
  const { scene } = useThree();
  const [geometry, setGeometry] = useState<THREE.BufferGeometry | null>(null);
  const pointsRef = useRef<THREE.Points | null>(null);

  useEffect(() => {
    let cancelled = false;
    onLoading(true);
    fetch(url)
      .then((r) => (r.ok ? r.arrayBuffer() : Promise.reject(new Error(`${r.status}`))))
      .then((buf) => {
        if (cancelled) return;
        const { count, pos, col } = parsePly(buf);
        const geom = new THREE.BufferGeometry();
        geom.setAttribute("position", new THREE.BufferAttribute(pos, 3));
        geom.setAttribute("color", new THREE.BufferAttribute(col, 3));
        geom.computeBoundingSphere();
        setGeometry(geom);
        onStats(`${count.toLocaleString()} 点`);
        onLoading(false);
      })
      .catch((e: Error) => {
        if (!cancelled) {
          onStats(`加载失败：${e.message}`);
          onLoading(false);
        }
      });
    return () => { cancelled = true; };
  }, [url, onLoading, onStats]);

  useEffect(() => {
    if (!geometry) return;
    // Point size must follow the cloud's own scale: photogrammetry clouds are metres
    // across, so a fixed 0.006 leaves only the densest spots visible.
    if (!geometry.boundingSphere) geometry.computeBoundingSphere();
    const radius = geometry.boundingSphere?.radius ?? 1;
    const mat = new THREE.PointsMaterial({
      size: Math.min(0.03, Math.max(0.012, radius * 0.012)),
      sizeAttenuation: true,
      vertexColors: true,
    });
    const pts = new THREE.Points(geometry, mat);
    scene.add(pts);
    pointsRef.current = pts;
    return () => {
      scene.remove(pts);
      geometry.dispose();
      mat.dispose();
    };
  }, [geometry, scene]);

  return null;
}

/** 3DGS world rendered by Spark (SparkRenderer sorts and blends the Gaussians). */
function SplatAsset({
  url,
  onLoading,
  onStats,
}: {
  url: string;
  onLoading: (v: boolean) => void;
  onStats: (text: string) => void;
}) {
  const { gl, scene, camera } = useThree();
  const controls = useThree((s) => s.controls) as unknown as
    | { target: THREE.Vector3; update: () => void }
    | null;

  // Dev-only hook so automated checks can frame the scene from arbitrary angles.
  useEffect(() => {
    if (!import.meta.env.DEV) return;
    (window as unknown as Record<string, unknown>).__sfSetCamera = (
      pos: number[],
      target: number[] = [0, 0, 0],
    ) => {
      camera.position.set(pos[0], pos[1], pos[2]);
      if (controls) {
        controls.target.set(target[0], target[1], target[2]);
        controls.update();
      }
    };
  }, [camera, controls]);

  useEffect(() => {
    onLoading(true);
    const spark = new SparkRenderer({ renderer: gl });
    scene.add(spark);
    const mesh = new SplatMesh({
      url,
      onLoad: () => {
        onStats("3DGS 已加载");
        onLoading(false);
      },
    });
    mesh.initialized.catch((e: unknown) => {
      console.error("splat load failed", e);
      onStats("3DGS 加载失败");
      onLoading(false);
    });
    // INRIA-convention PLY is Y-down; flip to the Y-up scene frame (Spark's own examples do the same)
    mesh.quaternion.set(1, 0, 0, 0);
    scene.add(mesh);
    return () => {
      scene.remove(mesh);
      scene.remove(spark);
      mesh.dispose();
      spark.dispose();
    };
  }, [url, gl, scene, onLoading, onStats]);
  return null;
}

function fileUrl(id: string, name: string) {
  return `/api/local-worlds/${encodeURIComponent(id)}/files/${encodeURIComponent(name)}`;
}

/** Render a textured or vertex-colored 3D mesh instead of a point cloud. */
const MAP_OVERLAYS = new Set(["Roads", "Trails", "Water"]);

function MeshModel({ url, onLoading, onStats, cam, tgt, mapMesh, showMapOverlays }: {
  url: string;
  onLoading: (v: boolean) => void;
  onStats: (text: string) => void;
  cam?: [number, number, number];
  tgt?: [number, number, number];
  mapMesh?: boolean;
  showMapOverlays: boolean;
}) {
  const { scene, camera, controls } = useThree() as unknown as {
    scene: THREE.Scene;
    camera: THREE.PerspectiveCamera;
    controls: { target: THREE.Vector3; update: () => void } | null;
  };
  const mapRoot = useRef<THREE.Object3D | null>(null);
  const showOverlays = useRef(showMapOverlays);
  useEffect(() => {
    showOverlays.current = showMapOverlays;
    mapRoot.current?.traverse((object) => {
      if (MAP_OVERLAYS.has(object.name)) object.visible = showMapOverlays;
    });
  }, [showMapOverlays]);

  // Fit the camera to the model's bounding sphere on load: reconstructed
  // meshes live in their own scale frame and the default small-object camera
  // leaves them as a speck in the corner (or clips inside them).
  const frameModel = (root: THREE.Object3D) => {
    const box = new THREE.Box3().setFromObject(root);
    const sphere = box.getBoundingSphere(new THREE.Sphere());
    if (!Number.isFinite(sphere.radius) || sphere.radius <= 0) return;
    const centre = tgt ? new THREE.Vector3(tgt[0], tgt[1], tgt[2]) : sphere.center.clone();
    camera.near = Math.max(sphere.radius / 500, 0.001);
    camera.far = sphere.radius * 60;
    // The `camera` field in world.json is authored for a normalised unit frame,
    // while photogrammetry meshes keep OpenMVS' own scale (metres to tens of
    // metres).  Using it verbatim puts the eye inside or far away from the
    // model, so only reuse it as a viewing *direction* and always frame by the
    // model's own bounding sphere.
    const dir = cam
      ? new THREE.Vector3(cam[0], cam[1], cam[2]).sub(centre)
      : new THREE.Vector3(0.55, mapMesh ? 0.85 : 0.35, 1);
    if (dir.lengthSq() < 1e-9) dir.set(0.55, 0.35, 1);
    dir.normalize();
    // Keep the model to the right of the information card while still using
    // the mesh centre for sizing. This is a small screen-space composition
    // offset, not a change to the asset coordinates.
    const right = new THREE.Vector3(0, 1, 0).cross(dir).normalize();
    const viewTarget = centre.clone().addScaledVector(right, -sphere.radius * 0.16);
    // Distance must clear the bounding sphere at this vertical FOV: at 55 deg a
    // sphere needs 1/sin(27.5) = 2.17 radii, so the old 1.35 put the eye inside
    // tall meshes and filled the screen with one corner of the texture.
    const vFov = (camera.fov * Math.PI) / 180;
    const fitDistance = (sphere.radius / Math.sin(vFov / 2)) * 1.12;
    controls?.target.copy(viewTarget);
    camera.position.copy(viewTarget).addScaledVector(dir, fitDistance);
    camera.updateProjectionMatrix();
    controls?.update();
  };

  useEffect(() => {
    let cancelled = false;
    let root: THREE.Object3D | null = null;
    onLoading(true);
    new GLTFLoader().load(
      url,
      (gltf) => {
        if (cancelled) return;
        root = gltf.scene;
        mapRoot.current = root;
        let verts = 0;
        root.traverse((o) => {
          if (mapMesh && MAP_OVERLAYS.has(o.name)) o.visible = showOverlays.current;
          const m = o as THREE.Mesh;
          if (m.isMesh && m.geometry) {
            const pos = m.geometry.getAttribute("position");
            verts += pos ? pos.count : 0;
            // OpenMVS preview GLBs carry POSITION + COLOR_0 only: no normals,
            // no material.  Lit materials then render black, so light the
            // vertex-coloured preview unlit and flat-shaded instead.
            const geom = m.geometry as THREE.BufferGeometry;
            if (!geom.getAttribute("normal")) geom.computeVertexNormals();
            const mat = m.material as THREE.Material | undefined;
            const textured = mat && (mat as THREE.MeshStandardMaterial).map;
            if (geom.getAttribute("color") && !textured && !mapMesh) {
              m.material = new THREE.MeshBasicMaterial({
                vertexColors: true,
                side: THREE.DoubleSide,
                toneMapped: false,
              });
            }
            if (mapMesh && mat instanceof THREE.MeshStandardMaterial) {
              const surface = mat.clone();
              surface.flatShading = m.name === "Buildings" || m.name === "Roofs";
              surface.metalness = 0;
              surface.roughness = 0.95;
              m.material = surface;
            }
          }
        });
        scene.add(root);
        frameModel(root);
        onStats(`${verts.toLocaleString()} 顶点`);
        onLoading(false);
      },
      undefined,
      (err) => {
        if (!cancelled) { onStats(`加载失败：${String(err)}`); onLoading(false); }
      },
    );
    return () => {
      cancelled = true;
      if (root) {
        mapRoot.current = null;
        scene.remove(root);
        root.traverse((o) => {
          const m = o as THREE.Mesh;
          if (m.isMesh) {
            m.geometry?.dispose();
            const mat = m.material as THREE.Material | THREE.Material[];
            if (Array.isArray(mat)) mat.forEach((x) => x.dispose()); else mat?.dispose();
          }
        });
      }
    };
    // eslint-disable-next-line react-hooks/exhaustive-deps
  }, [url, scene, mapMesh]);

  return (
    <>
      {mapMesh ? <hemisphereLight args={["#ecf5ff", "#bba784", 0.85]} /> : <ambientLight intensity={1.6} />}
      <directionalLight position={mapMesh ? [-6, 8, -4] : [4, 8, 6]} intensity={mapMesh ? 1.25 : 1.2} />
    </>
  );
}

const QUALITY: Record<string, { label: string; className: string }> = {
  accepted: { label: "验收通过", className: "border-emerald-400/40 bg-emerald-400/10 text-emerald-300" },
  needs_review: { label: "待复核", className: "border-amber-400/40 bg-amber-400/10 text-amber-300" },
  unreviewed: { label: "未验收", className: "border-slate-400/30 bg-slate-400/10 text-slate-300" },
  rejected: { label: "验收未通过", className: "border-rose-500/50 bg-rose-500/15 text-rose-300" },
  ok: { label: "几何可用", className: "border-emerald-400/40 bg-emerald-400/10 text-emerald-300" },
  low: { label: "质量偏低", className: "border-amber-400/40 bg-amber-400/10 text-amber-300" },
  concept: { label: "概念示意 · 几何不可用", className: "border-rose-400/40 bg-rose-400/10 text-rose-300" },
  fail: { label: "重建失败", className: "border-rose-500/50 bg-rose-500/15 text-rose-300" },
};

export default function LocalWorld() {
  const [worlds, setWorlds] = useState<LocalWorld[]>([]);
  const [searchParams, setSearchParams] = useSearchParams();
  const wanted = searchParams.get("w");
  const active = worlds.some((world) => world.id === wanted) ? wanted : worlds[0]?.id ?? null;
  const [loading, setLoading] = useState(false);
  const [error, setError] = useState<string | null>(null);
  const [stats, setStats] = useState<string>("");
  const [lightbox, setLightbox] = useState<string | null>(null);
  const [pointId, setPointId] = useState<MapPoint["osm_id"] | null>(null);
  const [mapOverlays, setMapOverlays] = useState(false);
  useEffect(() => {
    fetch("/api/local-worlds")
      .then((r) => (r.ok ? r.json() : Promise.reject(new Error(`${r.status}`))))
      .then((all: LocalWorld[]) => {
        const list = all.filter((w) => w.quality !== "fail" && w.mode !== "pano");
        setWorlds(list);
      })
      .catch((e: Error) => setError(`加载本地世界失败：${e.message}`));
  }, []);
  
  const world = useMemo(() => worlds.find((w) => w.id === active) ?? null, [worlds, active]);
  const points = useMemo(() => {
    const priority = (point: MapPoint) => ["viewpoint", "waterfall", "peak", "attraction"].includes(point.category ?? "") ? 0 : 1;
    return (world?.pois ?? []).filter((point) => Number.isFinite(point.y))
      .sort((left, right) => priority(left) - priority(right) || left.name.localeCompare(right.name));
  }, [world]);
  const selectedPoint = points.find((point) => point.osm_id === pointId) ?? null;
  const meshAsset = world?.files.find((f) => f.endsWith(".glb")) ?? null;
  const asset = world?.splat
    ? "splat.ply"
    : world?.files.find((f) => f.endsWith(".ply") || f.endsWith(".spz")) ?? null;
  const numPoints = world?.splat ? world.gaussians ?? world.points : world?.points ?? world?.gaussians;
  const quality = world?.quality ? QUALITY[world.quality] : null;
  const qualityWarningClass = world?.quality === "rejected" || world?.quality === "fail"
    || world?.quality === "concept"
    ? "border-rose-400/30 bg-rose-400/10 text-rose-200"
    : "border-amber-400/30 bg-amber-400/10 text-amber-100";

  useEffect(() => { setStats(""); setPointId(null); setMapOverlays(false); }, [active]);

  return (
    <div className="fixed inset-0 bg-[#07090d] text-slate-200">
      {world && (asset || meshAsset) ? (
        <>
          <Canvas
            key={world.id}
            camera={{ position: world.camera ?? [1.7, 1.2, 2.0], fov: 55, near: 0.01, far: 200 }}
            gl={{ antialias: false }}
            dpr={[1, 2]}
          >
            <color attach="background" args={["#07090d"]} />
            {meshAsset ? (
              <MeshModel url={fileUrl(world.id, meshAsset)} onLoading={setLoading} onStats={setStats}
                cam={world.camera} tgt={world.target} mapMesh={world.kind === "map-mesh"}
                showMapOverlays={!world.imagery || mapOverlays} />
            ) : world.splat ? (
              <SplatAsset url={fileUrl(world.id, asset as string)} onLoading={setLoading} onStats={setStats} />
            ) : (
              <PointCloud url={fileUrl(world.id, asset as string)} onLoading={setLoading} onStats={setStats} />
            )}
            <OrbitControls makeDefault enableDamping dampingFactor={0.08} target={world.target ?? [0, 0, 0]} />
            {world.kind === "map-mesh" && <MapPointFocus point={selectedPoint} />}
          </Canvas>

          {worlds.length > 1 && (
            <div className="absolute bottom-16 left-1/2 flex max-w-[72vw] -translate-x-1/2 items-center gap-2 overflow-x-auto whitespace-nowrap rounded-full bg-black/40 px-2 py-1 backdrop-blur [scrollbar-width:none]">
              {worlds.map((w) => (
                <button
                  key={w.id}
                  onClick={() => setSearchParams({ w: w.id })}
                  className={`shrink-0 whitespace-nowrap rounded-full border px-3 py-1 text-[12px] backdrop-blur transition ${
                    w.id === active
                      ? "border-cyan-400/60 bg-cyan-400/15 text-cyan-200"
                      : "border-white/10 bg-black/50 text-slate-400 hover:text-slate-200"
                  }`}
                >
                  {w.name}
                </button>
              ))}
            </div>
          )}

          <div className="pointer-events-none absolute left-5 top-5 w-[22rem] rounded-xl border border-white/10 bg-black/60 p-4 backdrop-blur">
            <div className="flex items-start justify-between gap-2">
              <div className="min-w-0 text-[11px] uppercase tracking-[0.18em] text-cyan-300/80">
                自部署 · {world.source ?? "local"}
              </div>
              {quality && (
                <span className={`shrink-0 whitespace-nowrap rounded border px-1.5 py-0.5 text-[10px] ${quality.className}`}>
                  {quality.label}
                </span>
              )}
            </div>
            <h1 className="mt-1 text-lg font-semibold text-white">{world.name}</h1>
            {world.kind === "map-mesh" && (
              <p className="pointer-events-auto mt-2 text-xs text-slate-300">
                <a className="underline" href="https://www.openstreetmap.org/copyright">© OpenStreetMap contributors</a>
                {" · "}<a className="underline" href="https://www.usgs.gov/3d-elevation-program">USGS 3DEP</a>
                {world.imagery && <>{" · "}{world.imagery.source
                  ? <a className="underline" href={world.imagery.source}>{world.imagery.credit}</a>
                  : world.imagery.credit}</>}
              </p>
            )}
            {world.imagery && (
              <label className="pointer-events-auto mt-3 flex w-fit items-center gap-2 text-xs text-slate-200">
                <input type="checkbox" checked={mapOverlays} onChange={(event) => setMapOverlays(event.target.checked)} />
                显示道路、步道和水体线条
              </label>
            )}
            {world.prompt && (
              <p className="mt-1 text-[12px] italic leading-relaxed text-slate-400">“{world.prompt}”</p>
            )}
            {world.note && <p className="mt-1 text-[12px] leading-relaxed text-slate-400">{world.note}</p>}
            {world.qualityReason && (
              <p className={`mt-2 rounded border px-2 py-1 text-[11px] leading-relaxed ${qualityWarningClass}`}>
                {world.qualityReason}
              </p>
            )}
            <dl className="mt-3 grid grid-cols-2 gap-x-4 gap-y-1 text-[12px]">
              {numPoints != null && (<><dt className="text-slate-500">{world.splat ? "高斯" : "点数"}</dt><dd className="text-right text-slate-200">{numPoints.toLocaleString()}</dd></>)}
              {world.verts != null && (<><dt className="text-slate-500">网格面数</dt><dd className="text-right text-slate-200">{world.faces?.toLocaleString()}</dd></>)}
              {world.elevation_grid && (<><dt className="text-slate-500">高程采样</dt><dd className="text-right text-slate-200">{world.elevation_grid.join(" × ")}</dd></>)}
              {world.images != null && (<><dt className="text-slate-500">输入视图</dt><dd className="text-right text-slate-200">{world.images}</dd></>)}
              {world.alignLoss != null && (<><dt className="text-slate-500">对齐 loss</dt><dd className="text-right text-slate-200">{world.alignLoss}</dd></>)}
              {world.overlap != null && (<><dt className="text-slate-500">跨视图重叠</dt><dd className="text-right text-slate-200">{world.overlap}</dd></>)}
              {world.consistencyPsnr != null && (<><dt className="text-slate-500">一致性 PSNR</dt><dd className="text-right text-slate-200">{world.consistencyPsnr.toFixed(1)} dB</dd></>)}
              {world.holdoutPsnr != null && (<><dt className="text-slate-500">留出视角 PSNR</dt><dd className="text-right text-slate-200">{world.holdoutPsnr.toFixed(1)} dB</dd></>)}
              {world.vramPeakGB != null && (<><dt className="text-slate-500">显存峰值</dt><dd className="text-right text-slate-200">{world.vramPeakGB} GB</dd></>)}
            </dl>
            {world.viewFiles && world.viewFiles.length > 0 && (
              <div className="mt-3 grid grid-cols-4 gap-1">
                {world.viewFiles.map((f) => (
                  <button
                    key={f}
                    type="button"
                    data-role="view-thumb"
                    onClick={() => setLightbox(fileUrl(world.id, f))}
                    className="pointer-events-auto aspect-square w-full overflow-hidden rounded border border-white/10 transition hover:border-cyan-400/60"
                    title="点击查看大图"
                  >
                    <img src={fileUrl(world.id, f)} alt={f} className="h-full w-full object-cover" />
                  </button>
                ))}
              </div>
            )}
          </div>

          {!loading && points.length > 0 && (
            <aside className="absolute bottom-28 right-5 w-52 rounded-xl border border-white/10 bg-black/65 p-3 text-xs backdrop-blur sm:bottom-24 sm:w-60">
              <div className="flex items-center justify-between gap-2">
                <label className="font-medium text-slate-100" htmlFor="map-poi">景点定位</label>
                {selectedPoint && <button className="text-cyan-300 hover:underline" onClick={() => setPointId(null)}>返回全景</button>}
              </div>
              <select id="map-poi" className="mt-2 w-full rounded border border-white/15 bg-slate-900 p-1.5"
                value={selectedPoint ? String(selectedPoint.osm_id) : ""}
                onChange={(event) => setPointId(points.find((point) => String(point.osm_id) === event.target.value)?.osm_id ?? null)}>
                <option value="">选择景点</option>
                {points.map((point) => <option key={point.osm_id} value={String(point.osm_id)}>{point.name}</option>)}
              </select>
            </aside>
          )}

          <div className="absolute bottom-4 left-1/2 -translate-x-1/2 rounded-full border border-white/10 bg-black/55 px-4 py-1.5 text-[12px] text-slate-400 backdrop-blur">
            拖拽旋转 · 滚轮缩放 · 右键平移
          </div>

          {stats && (
            <div className={`pointer-events-none absolute ${worlds.length > 1 ? "bottom-24" : "bottom-16"} left-1/2 -translate-x-1/2 rounded-full border border-white/10 bg-black/50 px-3 py-1 text-[11px] text-slate-400`}>
              {stats}
            </div>
          )}

          {loading && (
            <div className="pointer-events-none absolute inset-0 grid place-items-center">
              <div className="rounded-lg border border-white/10 bg-black/70 px-5 py-3 text-sm text-slate-300">
                正在加载 {asset} …
              </div>
            </div>
          )}

          {lightbox && (
            <div
              className="fixed inset-0 z-50 grid cursor-zoom-out place-items-center bg-black/92 p-6"
              onClick={() => setLightbox(null)}
              role="presentation"
            >
              <img
                src={lightbox}
                alt="预览"
                className="max-h-full max-w-full rounded-lg shadow-2xl"
                onClick={(e) => e.stopPropagation()}
              />
              <button
                type="button"
                onClick={() => setLightbox(null)}
                className="absolute right-5 top-5 rounded-lg border border-white/20 bg-black/60 px-3 py-1 text-sm text-slate-200"
              >
                关闭 ×
              </button>
            </div>
          )}
        </>
      ) : (
        <div className="grid h-full place-items-center">
          <div className="text-center text-sm text-slate-400">
            {error ?? (worlds.length ? "该世界没有可用的点云文件" : "正在读取本地世界列表…")}
          </div>
        </div>
      )}
    </div>
  );
}
