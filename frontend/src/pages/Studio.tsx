import { Component, ReactNode, Suspense, useEffect, useMemo, useRef, useState } from "react";
import { Link, useSearchParams } from "react-router-dom";
import { Canvas, useFrame, useThree } from "@react-three/fiber";
import {
  Grid,
  OrbitControls,
  TransformControls,
  useGLTF,
  useProgress,
} from "@react-three/drei";
import * as THREE from "three";
import { GLTFExporter } from "three/examples/jsm/exporters/GLTFExporter.js";
import { GLTFLoader } from "three/examples/jsm/loaders/GLTFLoader.js";
import { RoomEnvironment } from "three/examples/jsm/environments/RoomEnvironment.js";
import { api, clientId, type Job, type SceneRecord, parseProgress, parseResult } from "../api";
import { useI18n } from "../i18n";
import ModelBoundary from "./ModelBoundary";
import { Boxes, PackageCheck } from "lucide-react";
import { ruleParse, executeOps, sceneSummary, describeOps, type AgentOp, type AgentPlan, type ChatTurn } from "../agent";
import {
  buildStylizedScene,
  heightAt,
  sceneAtmosphere,
  STUDIO_FOG,
  WATER_CLOCK,
  type CameraShot,
  type ModelRef,
  type SceneLayout,
} from "../builders/scene";
import { ensureKits } from "../builders/kit";
import { sanitizeLayout } from "../builders/sanitize";
import { buildChineseScene } from "../builders/chinese";

/* ================= types ================= */

export interface Placement {
  uid: string;
  jobId?: string;
  primitive?: "cube" | "sphere" | "cylinder" | "cone" | "torus";
  template?: "chinese_scene";
  kind?: string;
  layout?: SceneLayout;
  color?: string;
  p: [number, number, number];
  r: [number, number, number];
  s: number;
}

type GizmoMode = "translate" | "rotate" | "scale";
type MatMode = "original" | "clay" | "wire";

interface SceneStats {
  objects: number;
  tris: number;
}

/* gizmo drag guard shared page-wide */
const tctlBusy = { current: false };

/* uid -> Object3D bridge shared between page UI and Canvas contents */
const groupBridge = { current: new Map<string, THREE.Group>() };

/* module-level renderer bridge for screenshot */
const renderBridge = {
  gl: null as THREE.WebGLRenderer | null,
  scene: null as THREE.Scene | null,
  camera: null as THREE.Camera | null,
};

const LS_KEY = "sf-studio-scene-v2";

function savePlacements(placements: Placement[]) {
  localStorage.setItem(
    LS_KEY,
    JSON.stringify(placements.map((pl) => ({ ...pl, uid: (pl.jobId ?? pl.kind ?? pl.primitive ?? "obj") + ":" + pl.uid }))),
  );
}

/* ================= placed model ================= */

interface PlacedModelProps {
  placement: Placement;
  measureMode: boolean;
  onMeasurePoint: (p: THREE.Vector3) => void;
  onSelect: (uid: string | null) => void;
  registerRef: (uid: string, obj: THREE.Group | null) => void;
  onFail?: () => void;
}

/** Normalize a loaded GLB: centered on x/z, bottom on y=0, max dim = targetSize. */
function fitGroundModel(obj: THREE.Object3D, targetSize: number): THREE.Object3D {
  const box = new THREE.Box3().setFromObject(obj);
  if (!box.isEmpty()) {
    const size = box.getSize(new THREE.Vector3());
    const max = Math.max(size.x, size.y, size.z) || 1;
    const s = targetSize / max;
    const c = box.getCenter(new THREE.Vector3());
    obj.scale.multiplyScalar(s);
    obj.position.set(-c.x * s, -box.min.y * s, -c.z * s);
  }
  return obj;
}

/** A reconstruction-library GLB referenced from a stylized scene's layout.models.
 *  Same defensive loading pattern as GltfPlaced: HEAD probe, async load, no crash. */
function ModelInScene({ spec, layout }: { spec: ModelRef; layout: SceneLayout }) {
  const [obj, setObj] = useState<THREE.Object3D | null>(null);
  const ref = useRef<THREE.Group>(null);

  useEffect(() => {
    let cancelled = false;
    let timer: number | undefined;
    const url = api.meshUrl(spec.jobId, true);
    const run = async () => {
      if (cancelled) return;
      try {
        const probe = await fetch(url, { method: "HEAD" });
        if (cancelled) return;
        if (!probe.ok) return; // asset unavailable — leave the slot empty
        new GLTFLoader().load(
          url,
          (g) => { if (!cancelled) setObj(g.scene); },
          undefined,
          () => undefined, // broken GLB inside the scene: stay empty, don't crash
        );
      } catch {
        if (!cancelled) timer = window.setTimeout(run, 10000); // 202 pulling — retry
      }
    };
    run();
    return () => { cancelled = true; if (timer) window.clearTimeout(timer); };
  }, [spec.jobId]);

  useEffect(() => {
    const g = ref.current;
    if (!g || !obj) return;
    g.traverse((o) => {
      const mesh = o as THREE.Mesh;
      if (mesh.isMesh) {
        mesh.castShadow = true;
        mesh.receiveShadow = true;
      }
    });
  }, [obj]);

  return (
    <group
      ref={ref}
      position={[spec.x, heightAt(layout, spec.x, spec.z), spec.z]}
      rotation={[0, spec.rot ?? 0, 0]}
      name="sf-model"
    >
      {obj && <primitive object={fitGroundModel(obj, spec.targetSize ?? 3)} />}
    </group>
  );
}

function StylizedPlaced({
  placement,
  registerRef,
}: PlacedModelProps) {
  const ref = useRef<THREE.Group>(null);
  const { scene } = useThree();
  const layout = placement.layout as SceneLayout;
  // CC0 kit models replace procedural geometry once async-loaded — rebuild once
  const [kitTick, setKitTick] = useState(0);
  useEffect(() => {
    let alive = true;
    ensureKits().then(() => {
      if (alive) setKitTick((t) => t + 1);
    });
    return () => {
      alive = false;
    };
  }, []);
  const group = useMemo(() => buildStylizedScene(layout), [layout, kitTick]);
  // time-of-day atmosphere: swap scene fog + drive the global light rig
  // while a stylized scene is mounted (restored on unmount)
  useEffect(() => {
    const atmo = sceneAtmosphere(layout);
    const fog = new THREE.Fog(atmo.color, atmo.near, atmo.far);
    fog.name = "sf-fog";
    scene.fog = fog;
    // dim the RoomEnvironment IBL — otherwise night scenes stay washed out
    scene.environmentIntensity = atmo.envIntensity;
    window.dispatchEvent(
      new CustomEvent("sf-scene-light", {
        detail: { intensity: atmo.sunIntensity, color: atmo.sunColor, ambient: atmo.ambient },
      }),
    );
    return () => {
      const st = new THREE.Fog(STUDIO_FOG.color, STUDIO_FOG.near, STUDIO_FOG.far);
      st.name = "studio-fog";
      scene.fog = st;
      scene.environmentIntensity = 1;
      window.dispatchEvent(new CustomEvent("sf-scene-light", { detail: { restore: true } }));
    };
  }, [layout, scene]);

  useEffect(() => {
    const g = ref.current;
    if (!g) return;
    g.userData.placementUid = placement.uid;
    registerRef(placement.uid, g);
    return () => registerRef(placement.uid, null);
  }, [placement.uid, registerRef]);

  useEffect(() => {
    const g = ref.current;
    if (!g) return;
    g.position.fromArray(placement.p);
    g.rotation.set(...placement.r);
    g.scale.setScalar(placement.s);
  }, [placement]);

  // one wrapper group: placement transform applies to the procedural scene AND
  // any GLB models referenced by layout.models (they live in the same frame)
  return (
    <group ref={ref}>
      <primitive object={group} />
      {layout.models?.map((m) => (
        <ModelBoundary key={m.id ?? m.jobId}>
          <ModelInScene spec={m} layout={layout} />
        </ModelBoundary>
      ))}
    </group>
  );
}

function PlacedModel(props: PlacedModelProps) {
  const pl = props.placement;
  if (pl.layout) return <StylizedPlaced {...props} />;
  if (pl.template === "chinese_scene") return <ChinesePlaced {...props} />;
  return pl.jobId ? <GltfPlaced {...props} /> : <PrimPlaced {...props} />;
}

function ChinesePlaced({
  placement,
  onSelect,
  registerRef,
}: PlacedModelProps) {
  const ref = useRef<THREE.Group>(null);
  const groups = useMemo(() => buildChineseScene({ kind: "hall" }), []);

  useEffect(() => {
    const g = ref.current;
    if (!g) return;
    g.userData.placementUid = placement.uid;
    registerRef(placement.uid, g);
    return () => registerRef(placement.uid, null);
  }, [placement.uid, registerRef]);

  useEffect(() => {
    const g = ref.current;
    if (!g) return;
    g.position.fromArray(placement.p);
    g.rotation.set(...placement.r);
    g.scale.setScalar(placement.s);
  }, [placement]);

  // rebuild children once per mount; clear then attach built groups
  useEffect(() => {
    const g = ref.current;
    if (!g) return;
    while (g.children.length) g.remove(g.children[0]);
    for (const gi of groups) {
      gi.group.position.set(gi.offset[0], gi.offset[1], gi.offset[2]);
      g.add(gi.group);
    }
  }, [groups]);

  void onSelect;
  return <group ref={ref} />;
}

function GltfPlaced({
  placement,
  onFail,
  registerRef,
}: PlacedModelProps) {
  // async callback load (not suspense): a failed/truncated GLB reports via
  // onFail and is removed — it can never crash the page
  const [sceneObj, setSceneObj] = useState<THREE.Group | null>(null);
  const ref = useRef<THREE.Group>(null);
  const onFailRef = useRef<(() => void) | undefined>(undefined);

  useEffect(() => {
    onFailRef.current = onFail;
  }, [onFail]);

  useEffect(() => {
    let cancelled = false;
    let timer: number | undefined;
    const url = api.meshUrl(placement.jobId as string, true);
    const attempt = (delay: number) => {
      if (cancelled) return;
      timer = window.setTimeout(run, delay);
    };
    const run = async () => {
      if (cancelled) return;
      try {
        const probe = await fetch(url, { method: "HEAD" });
        if (cancelled) return;
        if (!probe.ok) {
          // asset purged — stop trying
          setSceneObj(null);
          onFailRef.current?.();
          return;
        }
        new GLTFLoader().load(
          url,
          (g) => {
            if (cancelled) return;
            setSceneObj(g.scene);
          },
          undefined,
          () => {
            if (!cancelled) {
              setSceneObj(null);
              onFailRef.current?.();
            }
          },
        );
      } catch {
        attempt(10000);
      }
    };
    run();
    return () => { cancelled = true; if (timer) window.clearTimeout(timer); };
    // eslint-disable-next-line react-hooks/exhaustive-deps
  }, [placement.jobId]);

  useEffect(() => {
    const g = ref.current;
    if (!g) return;
    g.userData.placementUid = placement.uid;
    registerRef(placement.uid, g);
    g.traverse((o) => {
      const mesh = o as THREE.Mesh;
      if (mesh.isMesh) {
        mesh.castShadow = true;
        mesh.receiveShadow = true;
      }
    });
    return () => registerRef(placement.uid, null);
  }, [sceneObj, placement.uid, registerRef]);

  useEffect(() => {
    const g = ref.current;
    if (!g) return;
    g.position.fromArray(placement.p);
    g.rotation.set(...placement.r);
    g.scale.setScalar(placement.s);
  }, [placement]);

  return (
    <group ref={ref}>
      {sceneObj && <primitive object={sceneObj} />}
    </group>
  );
}

function PrimPlaced({
  placement,
  onSelect,
  registerRef,
}: PlacedModelProps) {
  const ref = useRef<THREE.Group>(null);

  useEffect(() => {
    const g = ref.current;
    if (!g) return;
    g.userData.placementUid = placement.uid;
    registerRef(placement.uid, g);
    return () => registerRef(placement.uid, null);
  }, [placement.uid, registerRef]);

  useEffect(() => {
    const g = ref.current;
    if (!g) return;
    g.position.fromArray(placement.p);
    g.rotation.set(...placement.r);
    g.scale.setScalar(placement.s);
  }, [placement]);

  return (
    <group
      ref={ref}
      onPointerDown={(e) => {
        e.stopPropagation();
        onSelect(placement.uid);
      }}
    >
      <mesh castShadow receiveShadow>
        {placement.primitive === "sphere" && <sphereGeometry args={[0.6, 32, 32]} />}
        {placement.primitive === "cylinder" && <cylinderGeometry args={[0.4, 0.4, 1.2, 32]} />}
        {placement.primitive === "cone" && <coneGeometry args={[0.5, 1.2, 32]} />}
        {placement.primitive === "torus" && <torusGeometry args={[0.45, 0.18, 16, 40]} />}
        {(!placement.primitive || placement.primitive === "cube") && (
          <boxGeometry args={[1, 1, 1]} />
        )}
        <meshStandardMaterial
          color={placement.color || "#9aa3b5"}
          roughness={0.55}
          metalness={0.1}
        />
      </mesh>
    </group>
  );
}

/** Bounds of a placement's content, excluding the sky background shell
 *  (wherever it sits in the subtree — wrapper groups included). */
function contentBox(root: THREE.Object3D, box: THREE.Box3): THREE.Box3 {
  root.traverse((o) => {
    let p: THREE.Object3D | null = o;
    while (p) {
      if (p.name === "sf-sky") return;
      p = p.parent;
    }
    const mesh = o as THREE.Mesh;
    if (mesh.isMesh) box.expandByObject(mesh);
  });
  return box;
}

/* ================= cinematic camera dolly ================= */

interface DollyState {
  shots: { pos: THREE.Vector3; look: THREE.Vector3; dur: number }[];
  seg: number;
  t: number;
  loop: boolean;
  fromPos: THREE.Vector3;
  fromLook: THREE.Vector3;
}

/** Plays layout.camera shots with smoothstep easing, transformed into the
 *  scene group's world frame. Any user interaction cancels the dolly. */
function CameraDolly() {
  const { camera, gl } = useThree();
  const controls = useThree((s) => s.controls) as unknown as
    | { target: THREE.Vector3; update: () => void }
    | null;
  const state = useRef<DollyState | null>(null);

  useEffect(() => {
    const start = (e: Event) => {
      const d = (e as CustomEvent).detail as { shots?: CameraShot[]; loop?: boolean; uid?: string };
      if (!d.shots?.length) return;
      // layout coords → world coords through the placement group's transform
      const g = d.uid ? groupBridge.current.get(d.uid) : null;
      if (g) g.updateWorldMatrix(true, false);
      const toWorld = (v: [number, number, number]) => {
        const p = new THREE.Vector3(...v);
        if (g) p.applyMatrix4(g.matrixWorld);
        return p;
      };
      state.current = {
        shots: d.shots.map((s) => ({ pos: toWorld(s.pos), look: toWorld(s.look), dur: s.dur ?? 6 })),
        seg: 0,
        t: 0,
        loop: d.loop === true,
        fromPos: camera.position.clone(),
        fromLook: (controls?.target ?? new THREE.Vector3(0, 1.2, 0)).clone(),
      };
    };
    const stop = () => {
      if (state.current) {
        state.current = null;
        window.dispatchEvent(new CustomEvent("sf-camera-dolly-end"));
      }
    };
    window.addEventListener("sf-camera-dolly", start);
    window.addEventListener("sf-camera-dolly-stop", stop);
    gl.domElement.addEventListener("pointerdown", stop);
    gl.domElement.addEventListener("wheel", stop);
    return () => {
      window.removeEventListener("sf-camera-dolly", start);
      window.removeEventListener("sf-camera-dolly-stop", stop);
      gl.domElement.removeEventListener("pointerdown", stop);
      gl.domElement.removeEventListener("wheel", stop);
    };
  }, [camera, controls, gl]);

  const look = useRef(new THREE.Vector3());
  useFrame((_, dt) => {
    const st = state.current;
    if (!st) return;
    const shot = st.shots[st.seg];
    if (!shot) {
      state.current = null;
      window.dispatchEvent(new CustomEvent("sf-camera-dolly-end"));
      return;
    }
    st.t += dt;
    const k = Math.min(1, st.t / shot.dur);
    const ease = k * k * (3 - 2 * k);
    const prev = st.seg === 0
      ? { pos: st.fromPos, look: st.fromLook }
      : { pos: st.shots[st.seg - 1].pos, look: st.shots[st.seg - 1].look };
    camera.position.lerpVectors(prev.pos, shot.pos, ease);
    look.current.lerpVectors(prev.look, shot.look, ease);
    if (controls) {
      controls.target.copy(look.current);
      controls.update();
    } else {
      camera.lookAt(look.current);
    }
    if (k >= 1) {
      st.t = 0;
      st.seg += 1;
      if (st.seg >= st.shots.length) {
        if (st.loop) {
          // seamless loop: next cycle eases from the last shot, not the start pos
          st.fromPos.copy(st.shots[st.shots.length - 1].pos);
          st.fromLook.copy(st.shots[st.shots.length - 1].look);
          st.seg = 0;
        } else {
          state.current = null;
          window.dispatchEvent(new CustomEvent("sf-camera-dolly-end"));
        }
      }
    }
  });
  return null;
}

/* ================= scene contents ================= */

interface SceneContentsProps {
  placements: Placement[];
  selectedUid: string | null;
  mode: GizmoMode;
  matMode: MatMode;
  showGrid: boolean;
  showShadow: boolean;
  exposure: number;
  frameSignal: number;
  exportSignal: number;
  sunIntensity: number;
  sunColor: string;
  ambIntensity: number;
  measureMode: boolean;
  measurePts: THREE.Vector3[];
  onMeasurePoint: (p: THREE.Vector3) => void;
  onPlacements: (p: Placement[]) => void;
  onSelect: (uid: string | null) => void;
  onStats: (s: SceneStats) => void;
  sceneFrameSignal: number;
}

function SceneContents({
  placements,
  selectedUid,
  mode,
  matMode,
  showGrid,
  showShadow,
  exposure,
  frameSignal,
  exportSignal,
  sunIntensity,
  sunColor,
  ambIntensity,
  measureMode,
  measurePts,
  onMeasurePoint,
  onPlacements,
  onSelect,
  onStats,
  sceneFrameSignal,
}: SceneContentsProps) {
  const { gl, scene, camera } = useThree();
  const { t } = useI18n();
  const sceneRootRef = useRef<THREE.Group>(null);
  const groupRefs = useRef(new Map<string, THREE.Group>());
  const placementsRef = useRef(placements);
  placementsRef.current = placements;

  /* measurement segment — imperative THREE.Line, rendered via <primitive>.
   * JSX <line> is unreliable across R3F versions ("Polyline is not part of
   * the THREE namespace"), so we own the object and just feed it points. */
  const measureLine = useMemo(() => {
    const geo = new THREE.BufferGeometry().setFromPoints([
      new THREE.Vector3(),
      new THREE.Vector3(),
    ]);
    return new THREE.Line(geo, new THREE.LineBasicMaterial({ color: "#ffb454" }));
  }, []);
  useEffect(() => {
    if (measurePts.length === 2) {
      measureLine.geometry.setFromPoints(measurePts);
    }
    measureLine.visible = measurePts.length === 2;
  }, [measurePts, measureLine]);

  /* ---- native pointer picking: bypass R3F events entirely ----
   * One deterministic path for both selection and measurement.
   */
  const raycaster = useMemo(() => new THREE.Raycaster(), []);
  const ndc = useMemo(() => new THREE.Vector2(), []);

  useEffect(() => {
    const el = gl.domElement;
    const handler = (ev: PointerEvent) => {
      if (tctlBusy.current) return;
      const rect = el.getBoundingClientRect();
      ndc.set(
        ((ev.clientX - rect.left) / rect.width) * 2 - 1,
        -((ev.clientY - rect.top) / rect.height) * 2 + 1,
      );
      raycaster.setFromCamera(ndc, camera);
      const targets: THREE.Object3D[] = [];
      for (const pl of placementsRef.current) {
        const g = groupRefs.current.get(pl.uid);
        if (g) targets.push(g);
      }
      if (!targets.length) return;
      const hits = raycaster.intersectObjects(targets, true);
      if (!hits.length) {
        if (!measureMode) onSelect(null);
        return;
      }
      const hit = hits[0];
      if (measureMode) {
        onMeasurePoint(hit.point.clone());
        return;
      }
      let cur: THREE.Object3D | null = hit.object;
      while (cur && !cur.userData.placementUid) cur = cur.parent;
      onSelect(cur ? (cur.userData.placementUid as string) : null);
    };
    el.addEventListener("pointerdown", handler);
    return () => el.removeEventListener("pointerdown", handler);
  }, [gl, camera, measureMode, onMeasurePoint, onSelect, raycaster, ndc]);

  function registerRef(uid: string, obj: THREE.Group | null) {
    if (obj) {
      groupRefs.current.set(uid, obj);
      groupBridge.current.set(uid, obj);
    } else {
      groupRefs.current.delete(uid);
      groupBridge.current.delete(uid);
    }
  }

  /* environment + render bridge */
  useEffect(() => {
    const pmrem = new THREE.PMREMGenerator(gl);
    scene.environment = pmrem.fromScene(new RoomEnvironment(), 0.04).texture;
    renderBridge.gl = gl;
    renderBridge.scene = scene;
    renderBridge.camera = camera;
    return () => {
      scene.environment = null;
      pmrem.dispose();
    };
  }, [gl, scene, camera]);

  /* keep bridge fresh on resize-induced camera changes */
  const shadowDirty = useRef(true);
  useFrame((_, dt) => {
    renderBridge.camera = camera;
    WATER_CLOCK.value += dt; // drives the water surface wobble
    if (shadowDirty.current) {
      gl.shadowMap.needsUpdate = true;
      shadowDirty.current = false;
    }
  });

  /* exposure */
  useEffect(() => {
    gl.toneMappingExposure = exposure;
  }, [gl, exposure]);

  /* shadow redraw on any visual change */
  useEffect(() => {
    shadowDirty.current = true;
  }, [placements, matMode, showGrid, showShadow, exposure]);

  /* stats */
  useEffect(() => {
    let tris = 0;
    let objects = 0;
    for (const g of groupRefs.current.values()) {
      objects += 1;
      g.traverse((o) => {
        const mesh = o as THREE.Mesh;
        if (mesh.isMesh) {
          const geo = mesh.geometry;
          tris += (geo.index ? geo.index.count : geo.attributes.position.count) / 3;
        }
      });
    }
    onStats({ objects, tris: Math.round(tris) });
  }, [placements.length, matMode, onStats]);

  /* re-report stats lazily: refs register async after model loads */
  let statTick = 0;
  const sceneFrameDone = useRef(0);
  const frameBox = useMemo(() => new THREE.Box3(), []);
  const frameCenter = useMemo(() => new THREE.Vector3(), []);
  const frameSize = useMemo(() => new THREE.Vector3(), []);
  useFrame(() => {
    // auto-frame the newest stylized scene once its group is registered;
    // the sky dome is excluded — it is a background shell, not content
    if (sceneFrameSignal !== sceneFrameDone.current) {
      const pl = [...placementsRef.current].reverse().find((p) => p.layout);
      const g = pl ? groupRefs.current.get(pl.uid) : null;
      if (g) {
        g.updateWorldMatrix(true, true);
        frameBox.makeEmpty();
        contentBox(g, frameBox);
        if (!frameBox.isEmpty()) {
          frameBox.getCenter(frameCenter);
          frameBox.getSize(frameSize);
          const span = Math.max(frameSize.x, frameSize.z);
          camera.position.set(
            frameCenter.x + span * 0.62,
            frameCenter.y + span * 0.4,
            frameCenter.z + span * 0.8,
          );
          sceneFrameDone.current = sceneFrameSignal;
        }
      }
    }
    statTick += 1;
    if (statTick % 90 === 0) {
      let tris = 0;
      let objects = 0;
      for (const g of groupRefs.current.values()) {
        objects += 1;
        g.traverse((o) => {
          const mesh = o as THREE.Mesh;
          if (mesh.isMesh) {
            const geo = mesh.geometry;
            tris += (geo.index ? geo.index.count : geo.attributes.position.count) / 3;
          }
        });
      }
      onStats({ objects, tris: Math.round(tris) });
    }
  });

  /* material modes */
  useEffect(() => {
    for (const pl of placements) {
      const g = groupRefs.current.get(pl.uid);
      if (!g) continue;
      g.traverse((o) => {
        const mesh = o as THREE.Mesh;
        if (!mesh.isMesh) return;
        if (!mesh.userData.origMat) mesh.userData.origMat = mesh.material;
        if (matMode === "original") mesh.material = mesh.userData.origMat;
        else if (matMode === "clay") {
          if (!mesh.userData.clay)
            mesh.userData.clay = new THREE.MeshStandardMaterial({
              color: 0x9aa3b5,
              roughness: 0.62,
              metalness: 0.05,
            });
          mesh.material = mesh.userData.clay;
        } else {
          if (!mesh.userData.wire) {
            const base = mesh.userData.origMat as THREE.MeshStandardMaterial;
            const m = base.clone();
            m.wireframe = true;
            mesh.userData.wire = m;
          }
          mesh.material = mesh.userData.wire;
        }
      });
    }
  }, [matMode, placements]);

  /* frame selected */
  useEffect(() => {
    if (frameSignal === 0 || !selectedUid) return;
    const g = groupRefs.current.get(selectedUid);
    if (!g) return;
    const box = contentBox(g, new THREE.Box3());
    if (box.isEmpty()) return;
    const center = box.getCenter(new THREE.Vector3());
    const size = box.getSize(new THREE.Vector3()).length();
    camera.position.set(center.x + size * 0.7, center.y + size * 0.45, center.z + size * 0.9);
  }, [frameSignal, selectedUid, camera]);

  /* export scene */
  useEffect(() => {
    if (exportSignal === 0 || !sceneRootRef.current) return;
    new GLTFExporter().parse(
      sceneRootRef.current,
      (buf) => {
        const a = document.createElement("a");
        a.href = URL.createObjectURL(new Blob([buf as ArrayBuffer], { type: "model/gltf-binary" }));
        a.download = "scene.glb";
        a.click();
      },
      () => undefined,
      { binary: true },
    );
  }, [exportSignal]);

  function commit(uid: string) {
    const g = groupRefs.current.get(uid);
    if (!g) return;
    onPlacements(
      placementsRef.current.map((pl) =>
        pl.uid === uid
          ? {
              ...pl,
              p: [g.position.x, g.position.y, g.position.z] as [number, number, number],
              r: [g.rotation.x, g.rotation.y, g.rotation.z] as [number, number, number],
              s: g.scale.x,
            }
          : pl,
      ),
    );
  }

  const selectedObj = selectedUid ? groupRefs.current.get(selectedUid) : undefined;

  return (
    <>
      <color attach="background" args={["#0b0e14"]} />
      <fog attach="fog" args={["#0b0e14", 60, 220]} />

      <ambientLight intensity={ambIntensity} color="#8fa3c8" />
      <directionalLight
        position={[8, 14, 6]}
        intensity={sunIntensity}
        color={sunColor}
        castShadow={showShadow}
        shadow-mapSize-width={2048}
        shadow-mapSize-height={2048}
        shadow-bias={-0.0004}
      >
        <orthographicCamera attach="shadow-camera" args={[-42, 42, 42, -42, 0.1, 160]} />
      </directionalLight>

      {showGrid && !placements.some((p) => p.layout) && (
        <Grid
          position={[0, 0.001, 0]}
          args={[40, 40]}
          cellSize={1}
          cellThickness={0.6}
          cellColor="#141a28"
          sectionSize={10}
          sectionThickness={1.1}
          sectionColor="#2a3350"
          fadeDistance={140}
          fadeStrength={1}
          infiniteGrid
        />
      )}
      <mesh rotation={[-Math.PI / 2, 0, 0]} position={[0, -0.001, 0]} receiveShadow>
        <circleGeometry args={[60, 48]} />
        <shadowMaterial opacity={0.32} />
      </mesh>

      <group ref={sceneRootRef}>
        <>
          {placements.map((pl) => (
            <ModelBoundary
              key={pl.uid}
              onFail={() => {
                onPlacements(
                  placementsRef.current.filter((p) => p.uid !== pl.uid),
                );
                window.dispatchEvent(
                  new CustomEvent("sf-toast", {
                    detail: `${(pl.jobId ?? "asset").slice(0, 10)} 加载失败(缓存不完整或远端不可达),已从场景移除`,
                  }),
                );
              }}
            >
              <PlacedModel
                placement={pl}
                measureMode={measureMode}
                onMeasurePoint={onMeasurePoint}
                onFail={() => {
                  onPlacements(
                    placementsRef.current.filter((p) => p.uid !== pl.uid),
                  );
                  window.dispatchEvent(
                    new CustomEvent("sf-toast", {
                      detail: `${(pl.jobId || "asset").slice(0, 10)} ${t("加载失败(缓存不完整或远端不可达),已从场景移除")}`,
                    }),
                  );
                }}
                registerRef={registerRef}
                onSelect={onSelect}
              />
            </ModelBoundary>
          ))}
        </>
      </group>

      {/* measurement markers + segment */}
      {measurePts.map((p, i) => (
        <mesh key={"mp" + i} position={p}>
          <sphereGeometry args={[0.04, 12, 12]} />
          <meshBasicMaterial color="#ffb454" />
        </mesh>
      ))}
      <primitive object={measureLine} />

      {selectedObj && !measureMode && (
        <TransformControls
          object={selectedObj}
          mode={mode}
          size={0.85}
          onMouseDown={() => {
            tctlBusy.current = true;
          }}
          onMouseUp={() => {
            tctlBusy.current = false;
            shadowDirty.current = true;
            if (selectedUid) commit(selectedUid);
          }}
        />
      )}

      <CameraDolly />

      <OrbitControls makeDefault enableDamping dampingFactor={0.08} target={[0, 1.2, 0]} />


    </>
  );
}


/* ================= asset thumbnail (mini live render) ================= */

function ThumbModel({ url }: { url: string }) {
  const gltf = useGLTF(url);
  const ref = useRef<THREE.Group>(null);
  useEffect(() => {
    const g = ref.current;
    if (!g) return;
    const box = new THREE.Box3().setFromObject(g);
    if (box.isEmpty()) return;
    const c = box.getCenter(new THREE.Vector3());
    const size = box.getSize(new THREE.Vector3()).length() || 1;
    g.position.sub(c);
    g.scale.setScalar(4.2 / size);
  }, [gltf]);
  useFrame((_, d) => {
    if (ref.current) ref.current.rotation.y += d * 0.9;
  });
  return (
    <group ref={ref}>
      <primitive object={gltf.scene} />
    </group>
  );
}

class ThumbBoundary extends Component<
  { children: ReactNode; jobId: string },
  { err: boolean }
> {
  state = { err: false };
  static getDerivedStateFromError() {
    return { err: true };
  }
  componentDidCatch() {
    /* asset mesh missing/truncated — thumb shows placeholder */
  }
  render() {
    if (this.state.err) {
      return (
        <div className="h-full w-full flex items-center justify-center bg-white/[.02]">
          <PackageCheck className="text-slate-700" size={36} />
        </div>
      );
    }
    return this.props.children;
  }
}

function AssetThumb({ jobId }: { jobId: string }) {
  return (
    <Canvas
      dpr={1}
      frameloop="always"
      camera={{ position: [3.4, 2.2, 3.8], fov: 40 }}
      gl={{ antialias: true, alpha: true, preserveDrawingBuffer: false }}
      style={{ width: "100%", height: "100%" }}
      onCreated={({ gl, scene }) => {
        gl.toneMapping = THREE.ACESFilmicToneMapping;
        const pmrem = new THREE.PMREMGenerator(gl);
        scene.environment = pmrem.fromScene(new RoomEnvironment(), 0.04).texture;
      }}
    >
      <ambientLight intensity={0.7} />
      <directionalLight position={[4, 6, 3]} intensity={2} />
      <ThumbBoundary jobId={jobId}>
        <Suspense fallback={null}>
          <ThumbModel url={api.meshUrl(jobId, true)} />
        </Suspense>
      </ThumbBoundary>
    </Canvas>
  );
}

/* ================= assets modal ================= */

function AssetsModal({
  jobs,
  inSceneIds,
  onPick,
  onTags,
  onClose,
}: {
  jobs: Job[];
  inSceneIds: Set<string>;
  onPick: (job: Job) => void;
  onTags: (id: string, tags: string) => void;
  onClose: () => void;
}) {
  const { t } = useI18n();
  const [tagFilter, setTagFilter] = useState("");
  const [editing, setEditing] = useState<string | null>(null);
  const [draft, setDraft] = useState("");
  const completed = jobs.filter((j) => j.status === "completed");
  const q = tagFilter.trim().toLowerCase();
  const filtered = q
    ? completed.filter((j) => `${j.id} ${j.tags ?? ""}`.toLowerCase().includes(q))
    : completed;
  return (
    <div className="fixed inset-0 z-40 bg-charcoal/70 backdrop-blur-sm flex items-center justify-center" onClick={onClose}>
      <div
        className="glass p-5 w-[720px] max-h-[80vh] flex flex-col relative"
        onClick={(e) => e.stopPropagation()}
      >
        <button
          className="absolute right-3 top-3 text-slate-500 hover:text-slate-200 text-lg"
          onClick={onClose}
        >
          ✕
        </button>
        <div className="font-bold mb-1">{t("资产库")}</div>
        <div className="text-slate-500 text-xs mb-3">
          {t("点击资产添加到场景 · 给资产打标签后,AI 可以按提示词把它放进场景")}
        </div>
        <input
          className="mb-3 bg-white/5 border border-white/10 rounded-lg px-3 py-1.5 text-xs text-slate-200 focus:outline-none focus:border-accent/60 placeholder:text-slate-600"
          placeholder={t("按标签或 ID 筛选,如:长桌 / 树 / 石雕")}
          value={tagFilter}
          onChange={(e) => setTagFilter(e.target.value)}
        />
        <div className="overflow-y-auto pr-1">
          <div className="grid grid-cols-3 gap-3">
            {filtered.map((j) => {
              const res = parseResult(j);
              const g = res?.geometryReport;
              const inScene = inSceneIds.has(j.id);
              const tags = (j.tags ?? "").split(/\s+/).filter(Boolean);
              return (
                <div
                  key={j.id}
                  className={`rounded-xl overflow-hidden border transition-colors cursor-pointer group ${
                    inScene ? "border-accent/50" : "border-white/10 hover:border-accent/40"
                  }`}
                >
                  <div className="h-24 bg-white/[.03] relative" onClick={() => { onPick(j); onClose(); }}>
                    <AssetThumb jobId={j.id} />
                    {inScene && (
                      <span className="absolute top-1.5 right-1.5 text-[10px] px-1.5 py-0.5 rounded-full bg-accent/25 text-accent">
                        ✓
                      </span>
                    )}
                  </div>
                  <div className="px-3 py-2.5">
                    <div className="font-mono text-[11px] text-slate-300 truncate">{j.id.slice(0, 16)}</div>
                    <div className="flex gap-1.5 mt-1.5 flex-wrap items-center">
                      {g?.triangles ? (
                        <span className="text-[10px] px-1.5 py-0.5 rounded-full bg-white/5 text-slate-400">
                          {(g.triangles / 1e6).toFixed(2)}M {t("面")}
                        </span>
                      ) : null}
                      {tags.map((tag) => (
                        <span
                          key={tag}
                          className="text-[10px] px-1.5 py-0.5 rounded-full bg-accent/15 text-accent/90"
                        >
                          {tag}
                        </span>
                      ))}
                      <button
                        className="text-[10px] px-1.5 py-0.5 rounded-full border border-white/10 text-slate-500 hover:text-slate-200 hover:border-white/25 transition-colors"
                        onClick={(e) => {
                          e.stopPropagation();
                          if (editing === j.id) { setEditing(null); return; }
                          setEditing(j.id);
                          setDraft(j.tags ?? "");
                        }}
                      >
                        {editing === j.id ? "取消" : t("标签")}
                      </button>
                    </div>
                    {editing === j.id && (
                      <div className="flex gap-1 mt-1.5">
                        <input
                          autoFocus
                          className="flex-1 min-w-0 bg-white/5 border border-white/10 rounded-md px-2 py-1 text-[11px] text-slate-200 focus:outline-none focus:border-accent/60"
                          placeholder={t("空格分隔,如:长桌 家具 木头")}
                          value={draft}
                          onChange={(e) => setDraft(e.target.value)}
                          onKeyDown={(e) => {
                            if (e.key === "Enter") {
                              onTags(j.id, draft);
                              setEditing(null);
                            }
                          }}
                        />
                        <button
                          className="text-[11px] px-2 rounded-md bg-accent/20 text-accent border border-accent/40"
                          onClick={() => {
                            onTags(j.id, draft);
                            setEditing(null);
                          }}
                        >
                          ✓
                        </button>
                      </div>
                    )}
                  </div>
                </div>
              );
            })}
          </div>
          {!filtered.length && (
            <div className="text-slate-500 text-xs text-center py-8">
              {t("没有匹配的资产,换个标签试试")}
            </div>
          )}
        </div>
      </div>
    </div>
  );
}

/* ================= cloud scenes modal ================= */

function ScenesModal({
  placements,
  onLoad,
  onClose,
}: {
  placements: Placement[];
  onLoad: (placements: Placement[]) => void;
  onClose: () => void;
}) {
  const { t } = useI18n();
  const [scenes, setScenes] = useState<SceneRecord[]>([]);
  const [name, setName] = useState("");
  const [busy, setBusy] = useState(false);
  const [err, setErr] = useState("");

  const refresh = () =>
    api.scenes().then(setScenes).catch((e) => setErr((e as Error).message));
  useEffect(() => {
    refresh();
    // eslint-disable-next-line react-hooks/exhaustive-deps
  }, []);

  const save = async () => {
    if (!placements.length) return setErr(t("当前场景为空"));
    setBusy(true);
    setErr("");
    try {
      await api.saveScene(name.trim() || t("未命名场景"), placements);
      setName("");
      await refresh();
    } catch (e) {
      setErr((e as Error).message);
    }
    setBusy(false);
  };

  const load = (rec: SceneRecord) => {
    try {
      const data = JSON.parse(rec.data) as Placement[];
      if (!Array.isArray(data)) throw new Error("invalid");
      onLoad(data.map((p) => ({
        ...p,
        layout: p.layout ? sanitizeLayout(p.layout).layout : p.layout,
      })));
      onClose();
    } catch {
      setErr(t("该存档数据无效"));
    }
  };

  return (
    <div className="fixed inset-0 z-40 bg-charcoal/70 backdrop-blur-sm flex items-center justify-center" onClick={onClose}>
      <div className="glass p-5 w-[520px] max-h-[76vh] flex flex-col relative" onClick={(e) => e.stopPropagation()}>
        <button className="absolute right-3 top-3 text-slate-500 hover:text-slate-200 text-lg" onClick={onClose}>
          ✕
        </button>
        <div className="font-bold mb-1">{t("云端场景")}</div>
        <div className="text-slate-500 text-xs mb-3">{t("保存在服务器数据库,换浏览器也能取回")}</div>
        <div className="flex gap-1.5 mb-3">
          <input
            className="flex-1 min-w-0 bg-white/5 border border-white/10 rounded-lg px-3 py-2 text-xs text-slate-200 focus:outline-none focus:border-accent/60 placeholder:text-slate-600"
            placeholder={t("场景名称")}
            value={name}
            onChange={(e) => setName(e.target.value)}
          />
          <button className="btn-primary-r shrink-0" disabled={busy} onClick={save}>
            {busy ? "…" : t("保存当前场景")}
          </button>
        </div>
        {err && <div className="text-red-300/80 text-xs mb-2">{err}</div>}
        <div className="overflow-y-auto pr-1 flex-1">
          {!scenes.length && (
            <div className="text-slate-500 text-xs text-center py-6">{t("还没有云端存档")}</div>
          )}
          {scenes.map((s) => (
            <div
              key={s.id}
              className="rounded-lg border border-white/10 px-3 py-2 mb-1.5 flex items-center gap-2 text-xs"
            >
              <div className="flex-1 min-w-0">
                <div className="text-slate-200 truncate">{s.name}</div>
                <div className="text-slate-600 text-[10px] font-mono">
                  {new Date(s.updated * 1000).toLocaleString()}
                </div>
              </div>
              <button className="btn-r px-2.5 py-1" onClick={() => load(s)}>
                {t("加载")}
              </button>
              <button
                className="px-2 py-1 rounded-lg border border-white/10 text-red-300/80 hover:bg-red-400/10 hover:border-red-400/40 transition-colors"
                onClick={async () => {
                  try {
                    await api.deleteScene(s.id);
                    await refresh();
                  } catch (e) {
                    setErr((e as Error).message);
                  }
                }}
              >
                {t("删除")}
              </button>
            </div>
          ))}
        </div>
      </div>
    </div>
  );
}

/* ================= loading overlay ================= */

function LoadingOverlay() {
  const { active, progress, item } = useProgress();
  if (!active) return null;
  return (
    <div className="fixed inset-0 z-40 bg-charcoal/70 backdrop-blur-sm flex items-center justify-center">
      <div className="glass px-7 py-5 min-w-[300px] text-center">
        <div className="font-bold">加载模型</div>
        <div className="h-[5px] bg-white/10 rounded mt-3.5 overflow-hidden">
          <div
            className="h-full accent-gradient transition-all duration-200"
            style={{ width: `${progress}%` }}
          />
        </div>
        <div className="text-slate-500 text-xs mt-2 truncate">{item}</div>
      </div>
    </div>
  );
}

/* ================= page ================= */

const stageCN: Record<string, string> = {
  features: "特征提取",
  matching: "匹配视角",
  mapping: "恢复相机",
  undistort: "去畸变",
  interface: "场景转换",
  densify: "稠密重建",
  reconstruct: "网格生成",
  refine: "网格精修",
  texture: "烘焙纹理",
  waiting_gpu: "等待 GPU",
  reconnecting: "连接恢复",
};

export default function Studio() {
  const { t } = useI18n();
  const [jobsLib, setJobsLib] = useState<Job[]>([]);
  const [placements, setPlacements] = useState<Placement[]>(() => {
    try {
      const raw = JSON.parse(localStorage.getItem(LS_KEY) || "[]") as Array<
        Omit<Placement, "uid"> & { uid: string }
      >;
      return raw.map((x) => ({
        ...x,
        uid: x.uid.includes(":") ? x.uid.split(":").slice(1).join(":") : x.uid,
        // old localStorage scenes are v1 layouts — upgrade through the sanitizer
        // (ids, style field, camera plan) so editing/运镜 work on them too
        layout: x.layout ? sanitizeLayout(x.layout).layout : x.layout,
      }));
    } catch {
      return [];
    }
  });
  const [selectedUid, setSelectedUid] = useState<string | null>(null);
  const [mode, setMode] = useState<GizmoMode>("translate");
  const [matMode, setMatMode] = useState<MatMode>("original");
  const [showGrid, setShowGrid] = useState(true);
  const [showShadow, setShowShadow] = useState(true);
  const [exposure, setExposure] = useState(1.0);
  const [frameSignal, setFrameSignal] = useState(0);
  const [exportSignal, setExportSignal] = useState(0);
  const [stats, setStats] = useState<SceneStats>({ objects: 0, tris: 0 });
  const [upOpen, setUpOpen] = useState(false);
  const [assetsOpen, setAssetsOpen] = useState(false);
  const [upStat, setUpStat] = useState("");
  const [toastMsg, setToastMsg] = useState("");
  const [matColor, setMatColor] = useState("#9aa3b5");
  const [matRough, setMatRough] = useState(0.62);
  const [matMetal, setMatMetal] = useState(0.05);
  const [sunIntensity, setSunIntensity] = useState(2.2);
  const [sunColor, setSunColor] = useState("#ffffff");
  const [ambIntensity, setAmbIntensity] = useState(0.35);
  const [measureMode, setMeasureMode] = useState(false);
  const [measurePts, setMeasurePts] = useState<THREE.Vector3[]>([]);
  const [sceneFrameSignal, setSceneFrameSignal] = useState(0);
  useEffect(() => {
    const h = () => setSceneFrameSignal((s) => s + 1);
    window.addEventListener("sf-frame-scene", h);
    return () => window.removeEventListener("sf-frame-scene", h);
  }, []);
  // dolly finished on its own (non-loop plan) — sync the toolbar pill
  useEffect(() => {
    const h = () => setDollyOn(false);
    window.addEventListener("sf-camera-dolly-end", h);
    return () => window.removeEventListener("sf-camera-dolly-end", h);
  }, []);
  // stylized scenes drive the light rig (time-of-day); restore on unmount
  const sunRef = useRef(sunIntensity);
  const sunColorRef = useRef(sunColor);
  const ambRef = useRef(ambIntensity);
  sunRef.current = sunIntensity;
  sunColorRef.current = sunColor;
  ambRef.current = ambIntensity;
  const savedLight = useRef<{ sun: number; color: string; amb: number } | null>(null);
  useEffect(() => {
    const h = (e: Event) => {
      const d = (e as CustomEvent).detail as {
        restore?: boolean; intensity?: number; color?: string; ambient?: number;
      };
      if (d.restore) {
        if (savedLight.current) {
          setSunIntensity(savedLight.current.sun);
          setSunColor(savedLight.current.color);
          setAmbIntensity(savedLight.current.amb);
          savedLight.current = null;
        }
        return;
      }
      if (!savedLight.current) {
        savedLight.current = { sun: sunRef.current, color: sunColorRef.current, amb: ambRef.current };
      }
      if (d.intensity !== undefined) setSunIntensity(d.intensity);
      if (d.color) setSunColor(d.color);
      if (d.ambient !== undefined) setAmbIntensity(d.ambient);
    };
    window.addEventListener("sf-scene-light", h);
    return () => window.removeEventListener("sf-scene-light", h);
  }, []);
  const [embedOpen, setEmbedOpen] = useState(false);
  const [promptText, setPromptText] = useState("");
  const refInput = useRef<HTMLInputElement>(null);
  const [refBusy, setRefBusy] = useState(false);
  const [agentBusy, setAgentBusy] = useState(false);
  const [agentLog, setAgentLog] = useState<string[]>([]);
  const [chatHistory, setChatHistory] = useState<ChatTurn[]>([]);
  const [dollyOn, setDollyOn] = useState(false);
  const [scenesOpen, setScenesOpen] = useState(false);

  const selectedPlacement = placements.find((p) => p.uid === selectedUid);
  const selectedJob = jobsLib.find((j) => j.id === selectedPlacement?.jobId);
  const selectedRes = selectedJob ? parseResult(selectedJob) : null;

  /* ?add=<jobId> deep link: auto-add once the job list is loaded */
  const [searchParams, setSearchParams] = useSearchParams();
  const addTarget = searchParams.get("add");
  useEffect(() => {
    if (!addTarget || !jobsLib.length) return;
    const job = jobsLib.find((j) => j.id === addTarget && j.status === "completed");
    if (job) {
      addToScene(job);
      setSearchParams({}, { replace: true });
    }
    // eslint-disable-next-line react-hooks/exhaustive-deps
  }, [addTarget, jobsLib]);

  function toast(msg: string, ms = 2600) {
    setToastMsg(msg);
    window.setTimeout(() => setToastMsg(""), ms);
  }

  async function submitRefImage(file: File) {
    if (refBusy) return;
    setRefBusy(true);
    const fd = new FormData();
    fd.append("file", file);
    try {
      const r = await fetch("/api/jobs", {
        method: "POST",
        body: fd,
        headers: { "X-SF-Client": clientId() },
      });
      const d = await r.json();
      if (!r.ok) throw new Error(typeof d.detail === "string" ? d.detail : `HTTP ${r.status}`);
      toast(`${t("参考图已提交重建")} · ${d.id.slice(0, 12)}`);
      const timer = window.setInterval(async () => {
        try {
          const job = await api.job(d.id);
          if (job.status === "completed") {
            window.clearInterval(timer);
            setJobsLib((prev) => [job, ...prev]);
            addToScene(job);
            setRefBusy(false);
            toast(t("参考图 3D 生成完成,已添加到场景"));
          } else if (job.status === "failed") {
            window.clearInterval(timer);
            setRefBusy(false);
            toast(t("参考图生成失败") + ": " + (job.error ?? "").slice(0, 80), 5000);
          }
        } catch {
          /* transient */
        }
      }, 4000);
    } catch (e) {
      setRefBusy(false);
      toast(t("提交失败") + ": " + (e as Error).message, 5000);
    }
  }

  function runOps(plan: AgentPlan) {
    if (!plan.ops.length) return;
    executeOps(plan.ops as AgentOp[], {
      placements,
      setPlacements,
      selectedUid,
      setSelectedUid,
      setMatMode: (m) => setMatMode(m === "wireframe" ? "wire" : m),
      setSunIntensity,
      setSunColor,
      setAmbIntensity,
      setExposure,
    }, toast);
  }

  async function runPrompt() {
    const prompt = promptText.trim();
    if (!prompt || agentBusy) return;
    setAgentBusy(true);
    // log what the user actually asked — the model's prose reply is often an
    // echo (Qwen-3B), so the transcript must show both sides explicitly
    setAgentLog((l) => [...l.slice(-8), `你: ${prompt}`]);
    const remember = (reply: string) =>
      setChatHistory((h) => [...h.slice(-6), { role: "user", content: prompt }, { role: "assistant", content: reply }]);
    const applied = (ops: AgentOp[], reply: string) => {
      // report executed ops, not the model's claim
      setAgentLog((l) => [...l.slice(-8), ops.length ? `AI: ${describeOps(ops)}` : `AI: ${reply}`]);
      remember(reply || describeOps(ops));
    };
    const localFallback = () => {
      const plan = ruleParse(prompt, placements);
      runOps(plan);
      applied(plan.ops as AgentOp[], plan.reply);
      setPromptText("");
    };
    try {
      // LLM first: it can author full layouts and address objects by id;
      // local rules stay as the offline/unavailable fallback
      const assets = jobsLib
        .filter((j) => j.status === "completed" && (j.tags ?? "").trim())
        .map((j) => ({ id: j.id, tags: j.tags }));
      const r = await fetch("/api/agent", {
        method: "POST",
        headers: { "Content-Type": "application/json" },
        body: JSON.stringify({
          prompt,
          scene: sceneSummary(placements),
          history: chatHistory,
          assets,
        }),
      });
      if (r.ok) {
        const plan = await r.json();
        if (plan.ok && Array.isArray(plan.ops) && plan.ops.length) {
          runOps({ ops: plan.ops as AgentOp[], reply: plan.reply || "llm", source: "llm" });
          applied(plan.ops as AgentOp[], plan.reply);
          setPromptText("");
          return;
        }
        if (plan.ok && plan.reply) {
          // LLM answered but had no applicable ops — show its reply
          setAgentLog((l) => [...l.slice(-8), `AI: ${plan.reply}`]);
          remember(plan.reply);
          setPromptText("");
          return;
        }
      }
      localFallback();
    } catch {
      localFallback();
    } finally {
      setAgentBusy(false);
    }
  }

  /* boot: load library with retry until backend answers */
  useEffect(() => {
    let cancelled = false;
    let attempt = 0;
    const load = () => {
      if (cancelled) return;
      attempt += 1;
      api
        .jobs()
        .then((list) => {
          if (cancelled) return;
          setJobsLib(list);
          const known = new Set(
            list.filter((j) => j.status === "completed").map((j) => j.id),
          );
          setPlacements((prev) => prev.filter((p) => p.primitive || p.layout || p.template || (p.jobId ? known.has(p.jobId) : false)));
        })
        .catch(() => {
          if (cancelled) return;
          if (attempt < 6) {
            window.setTimeout(load, 4000);
          } else {
            toast("后端不可达,请刷新重试", 5000);
          }
        });
    };
    load();
    // Poll the job library so reconstructions/assets appear without a manual
    // refresh. (Previously an early return above made this dead code.)
    const refresher = window.setInterval(() => {
      if (cancelled) return;
      api.jobs().then((list) => setJobsLib(list)).catch(() => undefined);
    }, 15000);
    return () => {
      cancelled = true;
      window.clearInterval(refresher);
    };
    // eslint-disable-next-line react-hooks/exhaustive-deps
  }, []);

  /* agent material ops applied to scene meshes */
  useEffect(() => {
    const h = (e: Event) => {
      const d = (e as CustomEvent).detail as {
        target: string; color?: string; roughness?: number; metalness?: number; selectedUid: string | null;
      };
      const targets = groupBridge.current;
      const applyTo = (g: THREE.Group) => {
        g.traverse((o) => {
          const m = (o as THREE.Mesh).material as THREE.MeshStandardMaterial;
          if (!m || !m.isMeshStandardMaterial) return;
          if (d.color !== undefined) m.color.set(d.color);
          if (d.roughness !== undefined) m.roughness = d.roughness;
          if (d.metalness !== undefined) m.metalness = d.metalness;
        });
      };
      if (d.target === "all") {
        for (const g of targets.values()) applyTo(g);
      } else if (d.selectedUid) {
        const g = targets.get(d.selectedUid);
        if (g) applyTo(g);
      }
    };
    window.addEventListener("sf-agent-material", h);
    return () => window.removeEventListener("sf-agent-material", h);
  }, []);

  /* toast events from inside the Canvas (ModelBoundary failures) */
  useEffect(() => {
    const h = (e: Event) => toast((e as CustomEvent).detail as string, 4000);
    window.addEventListener("sf-toast", h);
    return () => window.removeEventListener("sf-toast", h);
    // eslint-disable-next-line react-hooks/exhaustive-deps
  }, []);

  /* persist */
  useEffect(() => savePlacements(placements), [placements]);

  function addToScene(job: Job) {
    const uid = job.id + ":" + Math.random().toString(36).slice(2, 7);
    const n = placements.length;
    setPlacements([
      ...placements,
      { uid, jobId: job.id, p: [n * 2.5, 0, 0], r: [0, 0, 0], s: 1 },
    ]);
    setSelectedUid(uid);
    setMode("translate");
    toast(`已添加 ${job.id.slice(0, 10)}`);
  }

  async function saveJobTags(id: string, tags: string) {
    try {
      const updated = await api.setJobTags(id, tags.trim().slice(0, 200));
      setJobsLib((prev) => prev.map((j) => (j.id === id ? updated : j)));
      toast(t("标签已保存,AI 现在能按标签引用这个资产"));
    } catch (e) {
      toast("标签保存失败: " + (e as Error).message);
    }
  }

  function removeSelected() {
    if (!selectedUid) return;
    setPlacements(placements.filter((p) => p.uid !== selectedUid));
    setSelectedUid(null);
  }

  /* material editor: applies to every mesh material of the selected object */
  function applyMatEdit(patch: { color?: string; roughness?: number; metalness?: number }) {
    if (!selectedUid) return;
    const g = groupBridge.current.get(selectedUid);
    if (!g) return;
    g.traverse((o) => {
      const m = (o as THREE.Mesh).material as THREE.MeshStandardMaterial;
      if (!m || !m.isMeshStandardMaterial) return;
      if (patch.color !== undefined) m.color.set(patch.color);
      if (patch.roughness !== undefined) m.roughness = patch.roughness;
      if (patch.metalness !== undefined) m.metalness = patch.metalness;
    });
  }

  /* measurement */
  function onMeasurePoint(p: THREE.Vector3) {
    setMeasurePts((pts) => (pts.length >= 2 ? [p.clone()] : [...pts, p.clone()]));
  }
  const measureDist =
    measurePts.length === 2
      ? measurePts[0].distanceTo(measurePts[1])
      : null;
  function clearMeasure() {
    setMeasurePts([]);
  }

  /* scene file save/load */
  function saveSceneFile() {
    const a = document.createElement("a");
    a.href = URL.createObjectURL(
      new Blob([JSON.stringify(placements, null, 2)], { type: "application/json" }),
    );
    a.download = "studio-scene.json";
    a.click();
    toast("场景文件已保存");
  }
  function loadSceneFile(file: File) {
    file
      .text()
      .then((t) => {
        const data = JSON.parse(t) as Placement[];
        if (!Array.isArray(data)) throw new Error("invalid");
        setPlacements(data.map((p) => ({
          ...p,
          layout: p.layout ? sanitizeLayout(p.layout).layout : p.layout,
        })));
        toast(`场景已加载: ${data.length} 个对象`);
      })
      .catch((e) => toast("加载失败: " + (e as Error).message));
  }

  /* cinematic dolly over the active scene's camera plan */
  function toggleDolly() {
    if (dollyOn) {
      window.dispatchEvent(new CustomEvent("sf-camera-dolly-stop"));
      setDollyOn(false);
      return;
    }
    const pl = [...placements].reverse().find((p) => p.layout);
    if (!pl?.layout) return toast("先生成或加载一个场景");
    const cam = pl.layout.camera ?? sanitizeLayout(pl.layout).layout.camera;
    if (!cam?.shots?.length) return toast("该场景没有运镜数据");
    window.dispatchEvent(
      new CustomEvent("sf-camera-dolly", {
        detail: { shots: cam.shots, loop: cam.loop, uid: pl.uid },
      }),
    );
    setDollyOn(true);
  }

  function openEmbed() {
    if (!selectedPlacement) return toast("先添加并选中一个模型");
    setEmbedOpen(true);
  }

  /* keyboard */
  useEffect(() => {
    const h = (e: KeyboardEvent) => {
      const el = document.activeElement;
      if (el && ["INPUT", "TEXTAREA", "SELECT"].includes(el.tagName)) return;
      const k = e.key.toLowerCase();
      if (k === "escape") {
        setSelectedUid(null);
        setMeasureMode(false);
        clearMeasure();
      }
      if (k === "w") setMode("translate");
      if (k === "e") setMode("rotate");
      if (k === "r") setMode("scale");
      if (k === "m") {
        setMeasureMode(!measureMode);
        clearMeasure();
      }
      if (k === "f" && selectedUid) setFrameSignal((n) => n + 1);
      if ((k === "delete" || k === "x") && selectedUid) removeSelected();
    };
    window.addEventListener("keydown", h);
    return () => window.removeEventListener("keydown", h);
    // eslint-disable-next-line react-hooks/exhaustive-deps
  }, [selectedUid, placements, measureMode]);

  /* screenshot */
  function screenshot() {
    const { gl, scene, camera } = renderBridge;
    if (!gl || !scene || !camera) return;
    gl.render(scene, camera);
    const a = document.createElement("a");
    a.href = gl.domElement.toDataURL("image/png");
    a.download = "studio-view.png";
    a.click();
    toast("视图截图已保存");
  }

  function exportGlb() {
    if (!placements.length) return toast("场景为空");
    setExportSignal((n) => n + 1);
    toast("场景 GLB 导出中…");
  }

  async function submitUpload(files: File[]) {
    if (files.length < 3) {
      setUpStat("⚠ 至少需要 3 张不同视角的照片");
      return;
    }
    setUpStat(`上传 ${files.length} 张中…`);
    try {
      const d = await api.submitReconstruction(files);
      setUpStat(`✅ 已入队 ${d.id}\n等待云端 GPU 重建…`);
      const timer = window.setInterval(async () => {
        try {
          const job = await api.job(d.id);
          const p = parseProgress(job);
          const s = t(stageCN[p?.stage ?? ""] ?? "等待 GPU");
          setUpStat(
            `⚙ ${s} · 已运行 ${Math.round(p?.elapsedSeconds ?? 0)} 秒\n(id: ${d.id.slice(0, 14)})`,
          );
          if (job.status === "completed") {
            window.clearInterval(timer);
            const res = parseResult(job);
            setUpStat(`🎉 重建完成! 耗时 ${Math.round(res?.elapsedSeconds ?? 0)} 秒`);
            setJobsLib((prev) => [job, ...prev]);
            toast("重建完成,可在资产库添加到场景");
          } else if (job.status === "failed") {
            window.clearInterval(timer);
            setUpStat("❌ 重建失败: " + (job.error ?? "").slice(0, 160));
          }
        } catch {
          /* transient */
        }
      }, 3000);
    } catch (e) {
      setUpStat("❌ " + (e as Error).message);
    }
  }

  return (
    <div className="h-screen page-bg text-slate-200 overflow-hidden relative">
      <h1 className="sr-only">3D 工作台｜在线查看、编辑与导出 GLB – Scoil3</h1>
      {/* top bar */}
      <div className="fixed top-3 left-1/2 -translate-x-1/2 z-30 glass flex items-center gap-2 px-2.5 py-2">
        <a
          href="/"
          className="flex items-center gap-2 font-bold px-2 text-[13px] hover:opacity-80 transition-opacity"
          title="返回首页"
        >
          <span className="w-[18px] h-[18px] rounded-md accent-gradient inline-block" />
          Scoil3 <span className="text-slate-500 font-normal">Studio</span>
        </a>
        <div className="w-px h-5 bg-white/15" />
        <Link to="/generate" className="btn-r">{t("提示词生成 3D")}</Link>
        <button className="btn-primary-r" onClick={() => refInput.current?.click()}>
          🖼 {t("参考图生成 3D")}
        </button>
        <input
          ref={refInput}
          type="file"
          accept="image/png,image/jpeg"
          className="hidden"
          onChange={(e) => {
            const f = e.target.files?.[0];
            if (f) submitRefImage(f);
            e.target.value = "";
          }}
        />
        <button id="btn-shot" className="btn-r" onClick={screenshot}>
          📷 {t("视图截图")}
        </button>
        <button className="btn-r" onClick={exportGlb}>
          ⬇ {t("导出场景 GLB")}
        </button>
        <button className="btn-r" onClick={openEmbed}>⧉ {t("嵌入代码")}</button>
        <div className="w-px h-5 bg-white/15" />
        <button
          className="btn-r text-red-300 hover:bg-red-400/10 hover:border-red-400/40"
          onClick={() => {
            setPlacements([]);
            setSelectedUid(null);
          }}
        >
          {t("清空场景")}
        </button>
      </div>

      {/* left dock: scene outline */}
      <div className="fixed left-3 top-16 bottom-28 w-[262px] z-20 glass flex flex-col overflow-hidden">
        <div className="px-3.5 pt-3 pb-2 font-bold text-[13px] flex justify-between items-center">
          {t("场景对象")} <span className="text-slate-500 font-normal text-xs">{placements.length}</span>
        </div>
        <div className="flex-1 overflow-y-auto px-2 pb-2.5">
          {placements.length === 0 && (
            <div className="text-slate-500 text-xs leading-relaxed px-1.5 py-2">
              {t("场景为空。点击下方按钮从资产库添加,或用提示词生成。")}
            </div>
          )}
          {placements.map((pl) => {
            const job = jobsLib.find((x) => x.id === pl.jobId);
            const res = parseResult(job);
            const label = pl.primitive
              ? pl.primitive
              : pl.template
                ? pl.kind ?? "chinese_scene"
                : pl.layout
                  ? pl.layout.label ?? "style_scene"
                  : (pl.jobId ?? "asset").slice(0, 14);
            const selectedNow = pl.uid === selectedUid;
            return (
              <div
                key={pl.uid}
                className={`rounded-lg px-2.5 py-2 mb-1.5 cursor-pointer border text-xs transition-colors ${
                  selectedNow
                    ? "bg-accent/15 border-accent/50 text-slate-200"
                    : "border-white/10 text-slate-400 hover:bg-white/5"
                }`}
                onClick={() => { setSelectedUid(pl.uid); setMode("translate"); }}
              >
                <div className="flex items-center justify-between gap-1">
                  <span className="truncate font-mono">{label}</span>
                  <button
                    className="text-slate-600 hover:text-red-300 transition-colors shrink-0"
                    title={t("移除")}
                    onClick={(e) => {
                      e.stopPropagation();
                      setPlacements(placements.filter((p) => p.uid !== pl.uid));
                      if (selectedUid === pl.uid) setSelectedUid(null);
                    }}
                  >
                    ✕
                  </button>
                </div>
                {res?.geometryReport?.triangles ? (
                  <div className="text-[10px] text-slate-600 mt-0.5 font-mono">
                    {(res.geometryReport.triangles / 1e6).toFixed(2)}M {t("面")}
                  </div>
                ) : null}
              </div>
            );
          })}
        </div>
        <div className="px-2 pb-2.5">
          <button
            className="w-full py-2.5 rounded-xl accent-gradient text-white font-semibold text-sm hover:brightness-110 transition inline-flex items-center justify-center gap-2"
            onClick={() => setAssetsOpen(true)}
          >
            <Boxes size={16} /> {t("添加资产")}
          </button>
        </div>
      </div>

            {/* gizmo pills */}
      <div className="fixed left-3 bottom-12 z-20 glass flex gap-1 p-1">
        {(
          [
            ["translate", "移动 W"],
            ["rotate", "旋转 E"],
            ["scale", "缩放 R"],
          ] as [GizmoMode, string][]
        ).map(([m, label]) => (
          <button
            key={m}
            className={`px-3 py-1.5 rounded-lg text-xs border transition-colors ${
              mode === m
                ? "bg-accent/20 border-accent/60 text-accent"
                : "border-white/10 hover:bg-white/5"
            }`}
            onClick={() => setMode(m)}
          >
            {t(label)}
          </button>
        ))}
        <div className="w-px bg-white/10 mx-0.5" />
        <button
          className={`px-3 py-1.5 rounded-lg text-xs border transition-colors ${
            measureMode
              ? "bg-amber-400/20 border-amber-400/60 text-amber-300"
              : "border-white/10 hover:bg-white/5"
          }`}
          onClick={() => {
            setMeasureMode(!measureMode);
            clearMeasure();
          }}
        >
          {t("测量 M")}
        </button>
      </div>

      {/* right dock */}
      <div className="fixed right-3 top-16 bottom-28 w-[252px] z-20 glass p-3 overflow-y-auto">
        <div className="mb-4">
          <h4 className="text-[11px] uppercase tracking-widest text-slate-500 mb-2">{t("选中对象")}</h4>
          {selectedPlacement ? (
            <div className="font-mono text-xs text-slate-300 break-all">
              {selectedPlacement.jobId
                ? selectedPlacement.jobId.slice(0, 16)
                : selectedPlacement.layout?.label ?? selectedPlacement.primitive ?? "scene"}
              {selectedRes?.geometryReport?.triangles ? (
                <div className="text-slate-500 mt-1">
                  {(selectedRes.geometryReport.triangles / 1e6).toFixed(2)}M {t("面")}
                  {selectedRes.geometryReport.uvTriangles
                    ? ` · UV ${Math.round(
                        (selectedRes.geometryReport.uvTriangles /
                          selectedRes.geometryReport.triangles) *
                          100,
                      )}%`
                    : ""}
                </div>
              ) : null}
            </div>
          ) : (
            <div className="text-slate-500 text-xs leading-relaxed">
              {t("点击视口中的模型选择,或从左侧资产库添加")}
            </div>
          )}
        </div>

        {selectedPlacement && (
          <>
            <div className="mb-4">
              <h4 className="text-[11px] uppercase tracking-widest text-slate-500 mb-2">{t("变换")}</h4>
              <PropRow
                label="X"
                value={selectedPlacement.p[0]}
                onChange={(v) =>
                  setPlacements(
                    placements.map((p) =>
                      p.uid === selectedUid ? { ...p, p: [v, p.p[1], p.p[2]] } : p,
                    ),
                  )
                }
              />
              <PropRow
                label="Y"
                value={selectedPlacement.p[1]}
                onChange={(v) =>
                  setPlacements(
                    placements.map((p) =>
                      p.uid === selectedUid ? { ...p, p: [p.p[0], v, p.p[2]] } : p,
                    ),
                  )
                }
              />
              <PropRow
                label="Z"
                value={selectedPlacement.p[2]}
                onChange={(v) =>
                  setPlacements(
                    placements.map((p) =>
                      p.uid === selectedUid ? { ...p, p: [p.p[0], p.p[1], v] } : p,
                    ),
                  )
                }
              />
              <PropRow
                label="rx°"
                value={THREE.MathUtils.radToDeg(selectedPlacement.r[0])}
                onChange={(v) =>
                  setPlacements(
                    placements.map((p) =>
                      p.uid === selectedUid
                        ? { ...p, r: [THREE.MathUtils.degToRad(v), p.r[1], p.r[2]] }
                        : p,
                    ),
                  )
                }
              />
              <PropRow
                label="ry°"
                value={THREE.MathUtils.radToDeg(selectedPlacement.r[1])}
                onChange={(v) =>
                  setPlacements(
                    placements.map((p) =>
                      p.uid === selectedUid
                        ? { ...p, r: [p.r[0], THREE.MathUtils.degToRad(v), p.r[2]] }
                        : p,
                    ),
                  )
                }
              />
              <PropRow
                label="rz°"
                value={THREE.MathUtils.radToDeg(selectedPlacement.r[2])}
                onChange={(v) =>
                  setPlacements(
                    placements.map((p) =>
                      p.uid === selectedUid
                        ? { ...p, r: [p.r[0], p.r[1], THREE.MathUtils.degToRad(v)] }
                        : p,
                    ),
                  )
                }
              />
              <PropRow
                label="s"
                value={selectedPlacement.s}
                onChange={(v) =>
                  setPlacements(
                    placements.map((p) => (p.uid === selectedUid ? { ...p, s: v } : p)),
                  )
                }
              />
            </div>
            <div className="mb-4">
              <h4 className="text-[11px] uppercase tracking-widest text-slate-500 mb-2">{t("显示")}</h4>
              <div className="flex gap-1.5 flex-wrap">
                {(
                  [
                    ["original", "原材质"],
                    ["clay", "素模"],
                    ["wire", "线框"],
                  ] as [MatMode, string][]
                ).map(([m, label]) => (
                  <button
                    key={m}
                    className={`px-2.5 py-1 rounded-lg text-[11.5px] border transition-colors ${
                      matMode === m
                        ? "bg-accent/20 border-accent/60 text-accent"
                        : "border-white/10 hover:bg-white/5"
                    }`}
                    onClick={() => setMatMode(m)}
                  >
                    {t(label)}
                  </button>
                ))}
              </div>
              <div className="mt-3 space-y-2">
                <div className="flex items-center gap-2">
                  <span className="text-[11px] text-slate-500 w-10">{t("基色")}</span>
                  <input
                    type="color"
                    value={matColor}
                    onChange={(e) => {
                      setMatColor(e.target.value);
                      applyMatEdit({ color: e.target.value });
                    }}
                    className="flex-1 h-7 bg-transparent border border-white/10 rounded cursor-pointer"
                  />
                </div>
                <div className="flex items-center gap-2">
                  <span className="text-[11px] text-slate-500 w-10">{t("粗糙")}</span>
                  <input
                    type="range"
                    min={0}
                    max={1}
                    step={0.01}
                    value={matRough}
                    onChange={(e) => {
                      const v = +e.target.value;
                      setMatRough(v);
                      applyMatEdit({ roughness: v });
                    }}
                    className="flex-1 accent-[#6c8cff]"
                  />
                  <span className="text-[11px] font-mono text-slate-500 w-7 text-right">
                    {matRough.toFixed(2)}
                  </span>
                </div>
                <div className="flex items-center gap-2">
                  <span className="text-[11px] text-slate-500 w-10">{t("金属")}</span>
                  <input
                    type="range"
                    min={0}
                    max={1}
                    step={0.01}
                    value={matMetal}
                    onChange={(e) => {
                      const v = +e.target.value;
                      setMatMetal(v);
                      applyMatEdit({ metalness: v });
                    }}
                    className="flex-1 accent-[#6c8cff]"
                  />
                  <span className="text-[11px] font-mono text-slate-500 w-7 text-right">
                    {matMetal.toFixed(2)}
                  </span>
                </div>
              </div>
              <div className="flex gap-1.5 mt-1.5">
                <button
                  className="btn-r flex-1 justify-center"
                  onClick={() => setFrameSignal((n) => n + 1)}
                >
                  聚焦 F
                </button>
                <button
                  className="btn-r flex-1 justify-center text-red-300 hover:bg-red-400/10 hover:border-red-400/40"
                  onClick={removeSelected}
                >
                  {t("移除")}
                </button>
              </div>
            </div>
          </>
        )}

        {measureMode && (
          <div className="mb-4 border border-amber-400/30 bg-amber-400/5 rounded-xl p-3">
            <div className="text-[11px] uppercase tracking-widest text-amber-300 mb-2">
              测量模式
            </div>
            <div className="text-xs text-slate-400 leading-relaxed">
              在模型表面点击两个点,实时读取两点距离(模型坐标单位)。
            </div>
            {measureDist !== null ? (
              <div className="mt-2 font-mono text-amber-300 text-xl">
                {measureDist.toFixed(3)}
                <span className="text-xs text-slate-500 ml-1.5">模型单位</span>
              </div>
            ) : measurePts.length === 1 ? (
              <div className="text-xs text-slate-500 mt-2">已选 1 点,再点一点完成测量</div>
            ) : null}
            <button
              className="mt-2 text-xs text-amber-300/80 hover:text-amber-300 hover:underline"
              onClick={clearMeasure}
            >
              清除测量点
            </button>
          </div>
        )}

        <div className="mb-4">
          <h4 className="text-[11px] uppercase tracking-widest text-slate-500 mb-2">{t("场景")}</h4>
          <div className="flex gap-1.5">
            <button
              className={`btn-r flex-1 justify-center ${showGrid ? "bg-accent/15 border-accent/40" : ""}`}
              onClick={() => setShowGrid(!showGrid)}
            >
              {t("网格")}
            </button>
            <button
              className={`btn-r flex-1 justify-center ${showShadow ? "bg-accent/15 border-accent/40" : ""}`}
              onClick={() => setShowShadow(!showShadow)}
            >
              {t("阴影")}
            </button>
            <button
              className={`btn-r flex-1 justify-center ${dollyOn ? "bg-accent/15 border-accent/40" : ""}`}
              onClick={toggleDolly}
              title={t("沿场景镜头计划运镜,任意拖拽即停止")}
            >
              {dollyOn ? t("停止运镜") : t("运镜")}
            </button>
          </div>
          <div className="mt-3 space-y-2">
            <div className="flex items-center gap-2">
              <span className="text-[11px] text-slate-500 w-10">{t("主灯")}</span>
              <input
                type="range"
                min={0}
                max={6}
                step={0.1}
                value={sunIntensity}
                onChange={(e) => setSunIntensity(+e.target.value)}
                className="flex-1 accent-[#6c8cff]"
              />
              <input
                type="color"
                value={sunColor}
                onChange={(e) => setSunColor(e.target.value)}
                className="w-7 h-7 bg-transparent border border-white/10 rounded cursor-pointer"
              />
            </div>
            <div className="flex items-center gap-2">
              <span className="text-[11px] text-slate-500 w-10">{t("环境")}</span>
              <input
                type="range"
                min={0}
                max={1.5}
                step={0.05}
                value={ambIntensity}
                onChange={(e) => setAmbIntensity(+e.target.value)}
                className="flex-1 accent-[#6c8cff]"
              />
            </div>
            <div className="flex gap-1.5">
              <button className="btn-r flex-1 justify-center" onClick={saveSceneFile}>
                {t("保存场景")}
              </button>
              <label className="btn-r flex-1 justify-center cursor-pointer">
                {t("加载场景")}
                <input
                  type="file"
                  accept=".json"
                  className="hidden"
                  onChange={(e) => {
                    const f = e.target.files?.[0];
                    if (f) loadSceneFile(f);
                  }}
                />
              </label>
            </div>
            <button className="btn-r w-full justify-center mt-1.5" onClick={() => setScenesOpen(true)}>
              ☁ {t("云端场景")}
            </button>
          </div>
          <div className="flex items-center gap-2 mt-3">
            <span className="text-[11px] text-slate-500 w-6">{t("亮度")}</span>
            <input
              type="range"
              min={0.2}
              max={2.5}
              step={0.05}
              value={exposure}
              onChange={(e) => setExposure(+e.target.value)}
              className="flex-1 accent-[#6c8cff]"
            />
          </div>
        </div>
      </div>

      {/* prompt bar */}
      <div className="fixed bottom-14 left-1/2 -translate-x-1/2 z-30 glass px-3 py-2.5 flex items-center gap-2 w-[560px]">
        <span className="text-accent font-mono text-xs shrink-0">AI ›</span>
        <input
          className="flex-1 min-w-0 bg-white/5 border border-white/10 rounded-lg px-3 py-2 text-sm text-slate-200 focus:outline-none focus:border-accent/60 placeholder:text-slate-600"
          placeholder={t("描述整个场景:湖边三座茅屋、西边一片竹林、黄昏薄雾 —— 也可以逐对象调整")}
          value={promptText}
          onChange={(e) => setPromptText(e.target.value)}
          onKeyDown={(e) => {
            // isComposing: the Enter that commits an IME composition must not submit
            if (e.key === "Enter" && !e.nativeEvent.isComposing && !agentBusy) runPrompt();
          }}
          disabled={agentBusy}
        />
        <button
          className="btn-primary-r shrink-0"
          disabled={agentBusy || !promptText.trim()}
          onClick={runPrompt}
        >
          {agentBusy ? t("生成中…") : t("执行")}
        </button>
        {agentLog.length > 0 && (
          <div className="absolute bottom-full mb-2 left-0 right-0 glass rounded-lg p-3 max-h-36 overflow-y-auto text-[11px] text-slate-400 space-y-1">
            {agentLog.map((l, i) => (
              <div key={i} className="font-mono">› {l}</div>
            ))}
          </div>
        )}
      </div>

      {/* bottom bar */}
      <div className="fixed bottom-3 left-1/2 -translate-x-1/2 z-30 glass px-4 py-1.5 text-xs text-slate-500 flex items-center gap-3">
        <span>
          {t("对象")} <b className="text-slate-200">{placements.length}</b>
        </span>
        <span>
          · {t("三角面")} <b className="text-slate-200">{stats.tris.toLocaleString()}</b>
        </span>
        <span>· {t("左键旋转 / 右键平移 / 滚轮缩放")}</span>
        <span>· {t("W 移动 E 旋转 R 缩放 F 聚焦 Del 移除")}</span>
      </div>

      {/* viewport */}
      <div className="fixed inset-0">
        <Canvas
          shadows
          dpr={[1, 1.75]}
          camera={{ position: [9, 6, 11], fov: 50, near: 0.05, far: 900 }}
          gl={{ antialias: true, preserveDrawingBuffer: true }}
          onCreated={({ gl }) => {
            gl.toneMapping = THREE.ACESFilmicToneMapping;
            gl.toneMappingExposure = exposure;
            gl.shadowMap.autoUpdate = false;
            renderBridge.gl = gl;
          }}
        >
          <SceneContents
            placements={placements}
            selectedUid={selectedUid}
            mode={mode}
            matMode={matMode}
            showGrid={showGrid}
            showShadow={showShadow}
            exposure={exposure}
            frameSignal={frameSignal}
            exportSignal={exportSignal}
            sunIntensity={sunIntensity}
            sunColor={sunColor}
            ambIntensity={ambIntensity}
            measureMode={measureMode}
            measurePts={measurePts}
            onMeasurePoint={onMeasurePoint}
            onPlacements={setPlacements}
            onSelect={setSelectedUid}
            onStats={setStats}
            sceneFrameSignal={sceneFrameSignal}
          />
        </Canvas>
      </div>

      <Suspense fallback={null} />
      {/* empty-scene guidance */}
      {placements.length === 0 && !agentBusy && (
        <div className="fixed inset-0 z-10 flex items-center justify-center pointer-events-none">
          <div className="text-center">
            <div className="text-2xl font-bold text-slate-500 mb-3">{t("场景为空")}</div>
            <div className="text-slate-600 text-sm leading-relaxed">
              {t("从左侧「添加资产」加入模型")}
              <br />
              {t("或直接在下方输入提示词生成")}
            </div>
          </div>
        </div>
      )}

      <LoadingOverlay />

      {upOpen && (
        <UploadModal onClose={() => setUpOpen(false)} stat={upStat} onSubmit={submitUpload} />
      )}

      {assetsOpen && (
        <AssetsModal
          jobs={jobsLib}
          inSceneIds={new Set(placements.filter((p) => p.jobId).map((p) => p.jobId as string))}
          onPick={addToScene}
          onTags={saveJobTags}
          onClose={() => setAssetsOpen(false)}
        />
      )}

      {scenesOpen && (
        <ScenesModal
          placements={placements}
          onLoad={(pls) => {
            setPlacements(pls);
            setChatHistory([]);
            setSelectedUid(null);
            window.dispatchEvent(new CustomEvent("sf-frame-scene"));
          }}
          onClose={() => setScenesOpen(false)}
        />
      )}

      {embedOpen && (
        <div className="fixed inset-0 z-40 bg-charcoal/70 backdrop-blur-sm flex items-center justify-center">
          <div className="glass p-6 w-[560px] relative">
            <button
              className="absolute right-3 top-3 text-slate-500 hover:text-slate-200 text-lg"
              onClick={() => setEmbedOpen(false)}
            >
              ✕
            </button>
            <div className="font-bold mb-1">嵌入到任意网页</div>
            <div className="text-slate-500 text-xs mb-3">
              把下面代码粘贴到任意 HTML 页面,即可嵌入当前模型的只读 3D 视图
              {selectedPlacement?.jobId ? `( ${selectedPlacement.jobId.slice(0, 14)} )` : ""}。
            </div>
            <textarea
              readOnly
              className="w-full h-28 bg-white/5 border border-white/10 rounded-lg p-3 text-xs font-mono text-slate-300 focus:outline-none"
              value={`<iframe src="${location.origin}/embed/${
                selectedPlacement?.jobId ?? ""
              }" width="100%" height="600" frameborder="0" allow="fullscreen"></iframe>`}
            />
            <button
              className="btn-r mt-3"
              onClick={() => {
                const ta = document.querySelector(
                  ".glass textarea",
                ) as HTMLTextAreaElement | null;
                if (ta) {
                  ta.select();
                  navigator.clipboard.writeText(ta.value);
                  toast("嵌入代码已复制");
                }
              }}
            >
              复制代码
            </button>
          </div>
        </div>
      )}

      {toastMsg && (
        <div className="fixed top-16 left-1/2 -translate-x-1/2 z-50 glass px-4 py-2 text-[12.5px]">
          {toastMsg}
        </div>
      )}
    </div>
  );
}

/* ================= upload modal ================= */

function UploadModal({
  onClose,
  stat,
  onSubmit,
}: {
  onClose: () => void;
  stat: string;
  onSubmit: (files: File[]) => void;
}) {
  const [hover, setHover] = useState(false);
  return (
    <div className="fixed inset-0 z-40 bg-charcoal/70 backdrop-blur-sm flex items-center justify-center">
      <div className="glass p-6 w-[470px] relative">
        <button
          className="absolute right-3 top-3 text-slate-500 hover:text-slate-200 text-lg"
          onClick={onClose}
        >
          ✕
        </button>
        <div className="font-bold mb-3">上传多视角图片 → 云端重建</div>
        <div
          className={`border-2 border-dashed rounded-xl px-4 py-9 text-center text-slate-500 leading-relaxed cursor-pointer transition-colors ${
            hover ? "border-accent/70 text-accent bg-accent/5" : "border-white/15"
          }`}
          onClick={() => document.getElementById("sf-upfile")?.click()}
          onDragOver={(e) => {
            e.preventDefault();
            setHover(true);
          }}
          onDragLeave={() => setHover(false)}
          onDrop={(e) => {
            e.preventDefault();
            setHover(false);
            if (e.dataTransfer.files.length) onSubmit(Array.from(e.dataTransfer.files));
          }}
        >
          点击选择或将 3~150 张不同视角的实拍照片拖拽到此处
          <div className="text-accent text-xs mt-1">jpg / png · 每张 ≤25MB · 总量 ≤512MB</div>
        </div>
        <input
          id="sf-upfile"
          type="file"
          accept="image/jpeg,image/png"
          multiple
          className="hidden"
          onChange={(e) => {
            if (e.target.files?.length) onSubmit(Array.from(e.target.files));
          }}
        />
        <div className="text-xs text-slate-500 mt-3 min-h-[40px] whitespace-pre-wrap leading-relaxed">
          {stat}
        </div>
      </div>
    </div>
  );
}

/* ================= shared row ================= */

function PropRow({
  label,
  value,
  onChange,
}: {
  label: string;
  value: number;
  onChange: (v: number) => void;
}) {
  return (
    <div className="flex gap-1.5 mb-1.5 items-center">
      <span className="w-8 text-slate-500 text-[11px] text-center">{label}</span>
      <input
        type="number"
        className="flex-1 min-w-0 bg-white/5 border border-white/10 rounded-md px-2 py-1 text-xs font-mono text-slate-200 focus:outline-none focus:border-accent/60"
        value={Number.isFinite(value) ? Math.round(value * 100) / 100 : 0}
        onChange={(e) => onChange(+e.target.value)}
      />
    </div>
  );
}
