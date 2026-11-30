for j in 08ed823fe8764b53888aef6288a9c367 cb744ec03d5849b3bebbfaa09e3cb1f8 86bc00af296d45dea88d35119a15d47f; do
  d=/root/spatialforge-rebuild/jobs/$j
  echo "== $j"
  du -sh "$d"/* 2>/dev/null | sort -rh | head -6
  du -sh "$d"/mvs/* 2>/dev/null | sort -rh | head -5
  ls -la "$d"/mvs/mesh.glb 2>&1
done
