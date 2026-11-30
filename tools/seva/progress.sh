echo "== log"; tail -8 /opt/wm/seva-setup.log 2>/dev/null
echo "== procs"; pgrep -af 'seva_setup|curl' | grep -v pgrep | cut -c1-160
F=/opt/wm/weights/seva/modelv1.1.safetensors
a=$(stat -c %s "$F" 2>/dev/null || echo 0); sleep 10; b=$(stat -c %s "$F" 2>/dev/null || echo 0)
awk -v a="$a" -v b="$b" 'BEGIN{
  sp=(b-a)/10; t=5056009640;
  printf "weights: %.2f / 5.06 GB (%.1f%%)  speed: %.2f MB/s", b/1e9, b*100/t, sp/1e6;
  if (sp>0) printf "  ETA: %.0f min", (t-b)/sp/60; print ""}'
ls -la /opt/wm/src/stable-virtual-camera/pyproject.toml 2>&1
df -h / | tail -1
