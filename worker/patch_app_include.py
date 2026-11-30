from pathlib import Path
p = Path("/root/openMVS-2/apps/RefineMesh/RefineMesh.cpp")
s = p.read_text()
needle = '#include "../../libs/MVS/Scene.h"'
replacement = needle + '\n#include "../../libs/MVS/MeshCompactionCUDA.h"'
if 'MeshCompactionCUDA.h' not in s:
    if needle not in s:
        raise SystemExit(repr(s[s.find('#include'):s.find('#include')+300]))
    s = s.replace(needle, replacement, 1)
    p.write_text(s)
print('ok', 'MeshCompactionCUDA.h' in p.read_text())
