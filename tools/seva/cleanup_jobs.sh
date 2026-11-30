# Remove reconstruction intermediates from finished job workspaces on A.
# Keeps: mvs/mesh.glb, source.zip, *.json, *.log (final asset, input, reports, logs).
# Deletes: *.dmap, colmap/, undistorted/, images/, and every other file under mvs/.
# Skips any workspace that a running process still references.
set -u
echo "== before"; df -h / | tail -1
for d in /root/spatialforge-rebuild/jobs/*/; do
  d=${d%/}; j=$(basename "$d")
  if pgrep -af -- "$j" | grep -v pgrep >/dev/null; then
    echo "SKIP $j (in use)"; continue
  fi
  before=$(du -sm "$d" | cut -f1)
  find "$d" -name '*.dmap' -delete
  rm -rf "$d/colmap" "$d/undistorted" "$d/images"
  if [ -d "$d/mvs" ]; then
    find "$d/mvs" -type f ! -name 'mesh.glb' ! -name '*.log' -delete
  fi
  after=$(du -sm "$d" | cut -f1)
  echo "$j ${before}MB -> ${after}MB  mesh.glb=$(stat -c %s "$d/mvs/mesh.glb" 2>/dev/null || echo none)"
done
apt-get clean
echo "== after"; df -h / | tail -1
