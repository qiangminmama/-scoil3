import { Suspense, useEffect, useMemo, useRef, useState } from "react";
import { Canvas, useThree } from "@react-three/fiber";
import { OrbitControls } from "@react-three/drei";
import * as THREE from "three";
import { RoomEnvironment } from "three/examples/jsm/environments/RoomEnvironment.js";
import { GLTFLoader } from "three/examples/jsm/loaders/GLTFLoader.js";
import type { ShowcaseItem } from "./HeroShowcase";

const SWITCH_MS = 6500;

function loadModel(url: string, attempt = 0): Promise<THREE.Group> {
  const loader = new GLTFLoader();
  const expected = 2;
  return new Promise((resolve, reject) => {
    loader.load(
      url,
      (gltf) => {
        const root = gltf.scene;
        root.updateMatrixWorld(true);
        const box = new THREE.Box3().setFromObject(root);
        const size = box.getSize(new THREE.Vector3()).length() || 1;
        const center = box.getCenter(new THREE.Vector3());
        const group = new THREE.Group();
        root.position.sub(center);
        root.scale.setScalar(5 / size);
        group.add(root);
        resolve(group);
      },
      undefined,
      (err) => {
        // LOD may be missing for older jobs: retry once with the full mesh.
        if (attempt < 2 && url.includes("lod=1")) {
          loadModel(url.replace("?lod=1", ""), attempt + 1).then(resolve).catch(reject);
          return;
        }
        if (attempt < expected && !url.startsWith("/models/")) {
          loadModel("/models/hero.glb", attempt + 1).then(resolve).catch(reject);
          return;
        }
        reject(err);
      },
    );
  });
}

function ShowcaseMesh({ group }: { group: THREE.Group }) {
  const { gl } = useThree();
  useEffect(() => {
    const max = gl.capabilities.getMaxAnisotropy();
    group.traverse((node) => {
      const mesh = node as THREE.Mesh;
      const materials = Array.isArray(mesh.material)
        ? mesh.material
        : mesh.material
          ? [mesh.material]
          : [];
      for (const material of materials) {
        const record = material as unknown as Record<string, unknown>;
        for (const key of ["map", "normalMap", "roughnessMap", "metalnessMap", "aoMap"]) {
          const texture = record[key] as THREE.Texture | null | undefined;
          if (texture) {
            texture.anisotropy = max;
            texture.needsUpdate = true;
          }
        }
      }
    });
  }, [group, gl]);
  return <primitive object={group} />;
}

export default function HeroCarousel({ items }: { items: ShowcaseItem[] }) {
  const [active, setActive] = useState(0);
  const [models, setModels] = useState<Record<string, THREE.Group>>({});

  const urls = useMemo(
    () =>
      items.map((item) => ({
        id: item.id,
        url: `/api/jobs/${item.id}/mesh?lod=1`,
      })),
    [items],
  );

  const inflight = useRef<Set<string>>(new Set());
  const loadedRef = useRef<Record<string, THREE.Group>>({});

  // Load the active model first, then warm the rest one at a time.
  useEffect(() => {
    let cancelled = false;
    const ordered = [
      ...urls.slice(active, active + 1),
      ...urls.slice(0, active),
      ...urls.slice(active + 1),
    ];
    const run = async () => {
      for (const entry of ordered) {
        if (cancelled) return;
        if (loadedRef.current[entry.id] || inflight.current.has(entry.id)) continue;
        inflight.current.add(entry.id);
        try {
          const group = await loadModel(entry.url);
          inflight.current.delete(entry.id);
          if (cancelled) return;
          loadedRef.current[entry.id] = group;
          setModels((prev) => (prev[entry.id] ? prev : { ...prev, [entry.id]: group }));
        } catch (err) {
          inflight.current.delete(entry.id);
          console.warn("hero model failed to load", entry.id, err);
        }
      }
    };
    void run();
    return () => {
      cancelled = true;
    };
  }, [urls, active]);

  useEffect(() => {
    if (items.length < 2) return;
    const timer = window.setInterval(() => {
      setActive((index) => (index + 1) % items.length);
    }, SWITCH_MS);
    return () => window.clearInterval(timer);
  }, [items.length]);

  const current = items[active % items.length];
  const group = current ? models[current.id] : undefined;

  return (
    <div className="absolute inset-0">
      <Canvas
        dpr={[1, 1.5]}
        camera={{ position: [5.6, 3.6, 7], fov: 42 }}
        gl={{ antialias: true, alpha: true }}
        onCreated={({ gl, scene }) => {
          gl.toneMapping = THREE.ACESFilmicToneMapping;
          const pmrem = new THREE.PMREMGenerator(gl);
          scene.environment = pmrem.fromScene(new RoomEnvironment(), 0.04).texture;
        }}
      >
        <ambientLight intensity={0.5} />
        <directionalLight position={[5, 8, 4]} intensity={1.6} />
        <Suspense fallback={null}>
          {group && current && <ShowcaseMesh key={current.id} group={group} />}
        </Suspense>
        <OrbitControls
          enableZoom={false}
          enablePan={false}
          enableDamping
          dampingFactor={0.06}
        />
      </Canvas>

      {!group && (
        <div className="absolute inset-0 grid place-items-center bg-charcoal/50 text-xs text-slate-400">
          正在加载 3D 作品…
        </div>
      )}

      {current && (
        <div className="absolute bottom-3 left-3 max-w-[65%] rounded-md border border-white/10 bg-black/50 px-2.5 py-1 text-[11px] text-slate-300 backdrop-blur-sm">
          <span className="text-slate-100">{current.title}</span>
          {current.meta && <span className="text-slate-500"> · {current.meta}</span>}
        </div>
      )}

      {items.length > 1 && (
        <div className="absolute bottom-3 right-3 flex items-center gap-1.5 rounded-md border border-white/10 bg-black/40 px-2 py-1.5 backdrop-blur-sm">
          {items.map((item, index) => (
            <button
              key={item.id}
              type="button"
              aria-label={`查看作品 ${index + 1}`}
              onClick={() => setActive(index)}
              className={`h-1.5 rounded-full transition-all ${
                index === active ? "w-5 bg-white/80" : "w-1.5 bg-white/30 hover:bg-white/60"
              }`}
            />
          ))}
        </div>
      )}
    </div>
  );
}
