# Read-only: per-stage timings from past jobs on A, to locate the real bottleneck.
echo '== job workspaces'
ls -dt /root/spatialforge-rebuild/jobs/*/ 2>/dev/null | head -12

echo
echo '== timings.jsonl (stage, seconds, exit)'
for t in $(ls -t /root/spatialforge-rebuild/jobs/*/timings.jsonl 2>/dev/null | head -6); do
  echo "-- $t"
  cat "$t"
  echo "-- config: $(cat "$(dirname "$t")/pipeline-config.json" 2>/dev/null | tr -d '\n')"
done

echo
echo '== OpenMVS internal phase timings from the newest logs'
for d in $(ls -dt /root/spatialforge-rebuild/jobs/*/ 2>/dev/null | head -4); do
  echo "---- $d"
  grep -hoE '(Estimated depth-maps|Depth-maps filtered|Densifying point-cloud completed|Fused .* points|Delaunay tetrahedralization|tetrahedras weighting|Graph-cut performed|Mesh reconstruction completed|Mesh refinement completed|Selecting best view|Generating texture atlas|Texturing completed|Scene (loaded|saved))[^\n]*' \
    "$d/mvs/"*.log "$d/inference.log" 2>/dev/null | sed 's/\s\+/ /g' | tail -40
done
