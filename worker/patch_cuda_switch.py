from pathlib import Path

p = Path("/root/openMVS-2/libs/MVS/SceneRefineCUDA.cpp")
s = p.read_text()
old = "\t\tif (!GpuCompactMesh(scene.mesh)) {"
new = "\t\tif (!CudaFinalizeEnabled() || !GpuCompactMesh(scene.mesh)) {"
if old not in s:
    raise SystemExit("compaction call not found")
s = s.replace(old, new, 1)
p.write_text(s)
print("patched cuda finalize switch")
