from pathlib import Path

p = Path("/root/openMVS-2/apps/RefineMesh/RefineMesh.cpp")
s = p.read_text()
if "MeshCompactionCUDA.h" not in s:
    s = s.replace('#include "Scene.h"', '#include "Scene.h"\n#include "MeshCompactionCUDA.h"', 1)
s = s.replace(
    "unsigned nMaxThreads;\nString strExportType;",
    "unsigned nMaxThreads;\nbool bCudaFinalize;\nString strExportType;",
    1,
)
s = s.replace(
    '("cuda-device", boost::program_options::value(&CUDA::desiredDeviceID)->default_value(-2), "CUDA device number to be used for mesh refinement (-2 - CPU processing, -1 - best GPU, >=0 - device index)")',
    '("cuda-device", boost::program_options::value(&CUDA::desiredDeviceID)->default_value(-2), "CUDA device number to be used for mesh refinement (-2 - CPU processing, -1 - best GPU, >=0 - device index)")\n'
    '\t\t("cuda-finalize", boost::program_options::value(&OPT::bCudaFinalize)->default_value(true), "use CUDA mesh finalization/compaction instead of the CPU Clean pass")',
    1,
)
needle = "boost::program_options::notify(OPT::vm);"
idx = s.rfind(needle)
if idx < 0:
    raise SystemExit("notify not found")
s = s[:idx + len(needle)] + "\n\tMVS::SetCudaFinalize(OPT::bCudaFinalize);" + s[idx + len(needle):]
p.write_text(s)
print("patched RefineMesh cuda-finalize option")
