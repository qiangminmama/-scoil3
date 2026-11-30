for j in 08ed823fe8764b53888aef6288a9c367 cb744ec03d5849b3bebbfaa09e3cb1f8 86bc00af296d45dea88d35119a15d47f; do
  d=/root/spatialforge-rebuild/jobs/$j
  n=$(find "$d" -name '*.dmap' | wc -l)
  s=$(find "$d" -name '*.dmap' -printf '%s\n' | awk '{t+=$1} END {printf "%.2f GB", t/1e9}')
  echo "$j dmap files=$n total=$s"
done
du -sh /var/cache/apt/archives 2>/dev/null
