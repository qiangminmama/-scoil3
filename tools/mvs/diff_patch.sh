# How far is the repo's CUDA SceneTexture.cpp from the v2.1.0 original?
V=/opt/wm/src/openMVS_v21/libs/MVS
P=/opt/mvs-cuda/patch
echo '== sizes / line counts'
wc -l $V/SceneTexture.cpp $P/SceneTexture.cpp $V/SceneRefineCUDA.cpp $P/SceneRefineCUDA.cpp

echo
echo '== unified diff stat: SceneTexture.cpp (v21 original -> repo CUDA version)'
diff -u $V/SceneTexture.cpp $P/SceneTexture.cpp > /tmp/tex.diff
echo "diff lines: $(wc -l < /tmp/tex.diff)"
echo "hunks: $(grep -c '^@@' /tmp/tex.diff)"
echo "added: $(grep -c '^+[^+]' /tmp/tex.diff)   removed: $(grep -c '^-[^-]' /tmp/tex.diff)"
echo
echo '== which hunks are CUDA-related vs unrelated drift?'
grep -n '^@@' /tmp/tex.diff | head -40

echo
echo '== added lines that are NOT cuda-related (= version drift we must not import)'
grep '^+[^+]' /tmp/tex.diff | grep -ivE 'cuda|gpu' | head -30

echo
echo '== same for SceneRefineCUDA.cpp'
diff -u $V/SceneRefineCUDA.cpp $P/SceneRefineCUDA.cpp > /tmp/ref.diff
echo "diff lines: $(wc -l < /tmp/ref.diff)  hunks: $(grep -c '^@@' /tmp/ref.diff)"
grep '^+[^+]' /tmp/ref.diff | head -20

echo
echo '== does v21 SceneTexture.cpp already have any CUDA branch?'
grep -c 'desiredDeviceID' $V/SceneTexture.cpp
echo '== v21 texture signature (to confirm the API matches)'
grep -n 'bool Scene::TextureMesh' $V/SceneTexture.cpp $P/SceneTexture.cpp
