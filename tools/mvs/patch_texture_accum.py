#!/usr/bin/env python3
"""Move the per-pixel face-map reduction in TextureMesh onto the GPU.

Target: OpenMVS v2.1.0 libs/MVS/SceneTexture.cpp on host A.

Why this step: in v2.1.0 the whole statistics block sits inside
`#pragma omp critical`, so for the 76-image job it runs 76 x 2.64 MPixels =
~200M iterations single-threaded, and the stage measured 3m51s.

Quality contract -- the GPU only computes the three per-face sums that the CPU
loop computed (quality, area, colour). Everything downstream stays byte-for-byte
v2.1.0:
  * the camera-angle weighting (`quality *= SQUARE(cosFaceCam)`) is untouched,
  * the `RGB2YCBCR(color / area)` conversion is untouched and still driven by the
    `areas` array, which we now fill from the GPU result,
  * colour channels are accumulated and rebuilt by memory index, so the BGR
    order of the OpenCV-backed image is preserved exactly.
The only numerical difference is the order of float additions inside each
per-face sum.

Unlike the older worker/patch_*.py scripts, every edit is asserted: an anchor
that does not match exactly once aborts without writing.
"""
import re
import shutil
import sys
from pathlib import Path

SRC = Path(sys.argv[1] if len(sys.argv) > 1
           else "/opt/mvs-cuda/src/libs/MVS/SceneTexture.cpp")
text = SRC.read_text(encoding="utf-8", errors="surrogateescape")
original = text


def sub_once(pattern, replacement, label, flags=0):
    global text
    matches = list(re.finditer(pattern, text, flags))
    if len(matches) != 1:
        raise SystemExit(f"ABORT [{label}]: expected 1 anchor match, found {len(matches)}")
    m = matches[0]
    # expand() so the \1 / \2 backreferences in the replacement are substituted;
    # plain concatenation would insert them literally.
    text = text[:m.start()] + m.expand(replacement) + text[m.end():]
    print(f"  ok [{label}]")


if "TextureMeshCUDA.h" in text:
    raise SystemExit("ABORT: SceneTexture.cpp already patched")

# ---- 1. include the kernel ABI -------------------------------------------
sub_once(
    r'#include "RectsBinPack\.h"\n',
    '#include "RectsBinPack.h"\n#include "TextureMeshCUDA.h"\n#include <vector>\n',
    "include",
)

# ---- 2. GPU reduction of the face map ------------------------------------
# Anchor on the exact v2.1.0 text from the end of the rasterizer loop through
# the start of the per-pixel accumulation loop.
anchor = (
    r'(\t\t// compute the projection area of visible faces\n'
    r'\t\t#if TEXOPT_FACEOUTLIER != TEXOPT_FACEOUTLIER_NA\n'
    r'\t\tCLISTDEF0IDX\(uint32_t,FIndex\) areas\(faces\.GetSize\(\)\);\n'
    r'\t\tareas\.Memset\(0\);\n'
    r'\t\t#endif\n)'
    r'(\t\t#ifdef TEXOPT_USE_OPENMP\n'
    r'\t\t#pragma omp critical\n'
    r'\t\t#endif\n'
    r'\t\t\{\n)'
)

gpu_block = r"""\1		// Reduce the face map on the GPU. This produces exactly the three
		// per-face sums the CPU loop below produces (gradient sum, pixel
		// count, per-channel colour sum); the camera-angle weighting and the
		// RGB2YCBCR conversion further down are left untouched, so only the
		// order of the float additions differs. Deliberately outside the
		// critical section: it touches no shared state, so views still run in
		// parallel. A GPU failure falls through to the CPU loop.
		std::vector<float> gpuQuality;
		std::vector<uint32_t> gpuArea;
		std::vector<float> gpuColor;
		bool gpuAccumulated(false);
		#ifdef _USE_CUDA
		if (CUDA::desiredDeviceID > -2 &&
			faceMap.isContinuous() && imageGradMag.isContinuous() && imageData.image.isContinuous())
		{
			const uint32_t faceCount((uint32_t)faces.GetSize());
			const uint32_t pixelCount((uint32_t)((size_t)faceMap.rows*faceMap.cols));
			gpuQuality.assign(faceCount, 0.f);
			gpuArea.assign(faceCount, 0u);
			gpuColor.assign((size_t)faceCount*3u, 0.f);
			gpuAccumulated = TextureMeshCUDAAccumulate(MAXF(CUDA::desiredDeviceID,0),
				reinterpret_cast<const uint32_t*>(faceMap.data),
				reinterpret_cast<const float*>(imageGradMag.data),
				reinterpret_cast<const uint8_t*>(imageData.image.data),
				pixelCount, faceCount,
				gpuQuality.data(), gpuArea.data(), gpuColor.data());
			if (!gpuAccumulated)
				VERBOSE("warning: CUDA face-map reduction failed on view %u; using the CPU path", idxView);
		}
		#endif
\2"""

sub_once(anchor, gpu_block, "gpu-accumulate")

# ---- 3. make the per-pixel CPU loop the fallback branch -------------------
loop_head = (
    r'(\t\t// faceQuality is influenced by :\n'
    r'(?:\t\t//[^\n]*\n)+)'
    r'(\t\tfor \(int j=0; j<faceMap\.rows; \+\+j\) \{\n)'
)
loop_repl = r"""\1		if (gpuAccumulated) {
			// Write the GPU sums in face order; identical content to the loop
			// below, so every later step behaves the same.
			FOREACH(idxFace, facesDatas) {
				const uint32_t area(gpuArea[idxFace]);
				if (!area)
					continue;
				FaceData& faceData = facesDatas[idxFace].AddEmpty();
				faceData.idxView = idxView;
				faceData.quality = gpuQuality[idxFace];
				#if TEXOPT_FACEOUTLIER != TEXOPT_FACEOUTLIER_NA
				areas[idxFace] = area;
				const float* const c = gpuColor.data()+(size_t)idxFace*3u;
				// Same component order as the `color += Color(pixel)` sum.
				faceData.color = Color(c[0], c[1], c[2]);
				#endif
			}
		} else
\2"""
sub_once(loop_head, loop_repl, "cpu-fallback-branch")

if text == original:
    raise SystemExit("ABORT: nothing changed")

backup = SRC.with_suffix(".cpp.orig")
if not backup.exists():
    shutil.copyfile(SRC, backup)
SRC.write_text(text, encoding="utf-8", errors="surrogateescape")
print(f"patched {SRC} (backup at {backup})")
print(f"  lines {original.count(chr(10))} -> {text.count(chr(10))}")
