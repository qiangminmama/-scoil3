from pathlib import Path

p = Path("/root/openMVS-2/libs/MVS/SceneRefineCUDA.cpp")
s = p.read_text()
if '#include "MeshCompactionCUDA.h"' not in s:
    s = s.replace('#include "Scene.h"', '#include "Scene.h"\n#include "MeshCompactionCUDA.h"', 1)
needle = "\t\tscene.mesh.Clean(1.f, 0.f, false, nCloseHoles, 0u, 0.f, true);"
idx = s.rfind(needle)
if idx < 0:
    raise SystemExit("final Clean not found")
replacement = """\t\tif (!GpuCompactMesh(scene.mesh)) {
\t\t\t// CPU fallback keeps the old topology behavior when the fast path
\t\t\t// cannot be used (or when no face is removed).
\t\t\tscene.mesh.Clean(1.f, 0.f, false, nCloseHoles, 0u, 0.f, true);
\t\t}"""
s = s[:idx] + replacement + s[idx + len(needle):]
p.write_text(s)
print("patched final Clean")
