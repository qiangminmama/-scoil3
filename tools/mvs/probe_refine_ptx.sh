S=/opt/wm/src/openMVS_v21/libs/MVS
echo '== g_szMeshRefineModule: where defined, and is it PTX source?'
grep -rn 'g_szMeshRefineModule' /opt/wm/src/openMVS_v21/ 2>/dev/null | head
echo '-- first lines of its definition'
grep -n 'g_szMeshRefineModule' $S/SceneRefineCUDA.cpp | head -2
L=$(grep -n 'g_szMeshRefineModule' $S/SceneRefineCUDA.cpp | head -1 | cut -d: -f1)
[ -n "$L" ] && sed -n "${L},$((L+12))p" $S/SceneRefineCUDA.cpp
echo '-- does it contain PTX entry points?'
grep -cE '\.visible \.entry|\.entry ProjectMesh' $S/SceneRefineCUDA.cpp
grep -oE '\.entry [A-Za-z]+' $S/SceneRefineCUDA.cpp | sort -u | head -15

echo
echo '== installed RefineMesh: does it embed that PTX?'
strings -a /usr/local/bin/RefineMesh 2>/dev/null | grep -cE '\.visible \.entry|\.target sm_|ProjectMesh'
strings -a /usr/local/bin/RefineMesh 2>/dev/null | grep -oE '\.target sm_[0-9]+|\.entry [A-Za-z]+' | sort -u | head -15

echo
echo '== was SceneRefineCUDA.cpp compiled in? (symbol present in binary)'
nm -C /usr/local/bin/RefineMesh 2>/dev/null | grep -i 'MeshRefineCUDA' | head -5 || echo '(no symbols: stripped binary)'
strings -a /usr/local/bin/RefineMesh | grep -oE 'MeshRefineCUDA|RefineMeshCUDA|SceneRefineCUDA[^ ]*' | sort -u | head

echo
echo '== PatchMatchCUDA: what arch is the embedded code built for?'
strings -a /usr/local/bin/DensifyPointCloud | grep -oE '\.target sm_[0-9]+' | sort -u
cuobjdump --list-elf /usr/local/bin/DensifyPointCloud 2>/dev/null | head -8
cuobjdump --list-ptx /usr/local/bin/DensifyPointCloud 2>/dev/null | head -8
