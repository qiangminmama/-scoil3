# Stop the slow on-host weight download. Match by PID list so this shell is not killed.
for p in $(pgrep -f '/opt/wm/seva_setup.sh') $(pgrep -f 'curl.*modelv1.1.safetensors'); do
  [ "$p" = "$$" ] || kill "$p" 2>/dev/null
done
sleep 1
pgrep -af 'seva_setup|curl' | grep -v pgrep || echo "remote download stopped"
# Discard the partial on-host download; the local upload writes its own .partial.
rm -f /opt/wm/weights/seva/modelv1.1.safetensors
ls -la /opt/wm/weights/seva/ 2>&1
df -h / | tail -1
