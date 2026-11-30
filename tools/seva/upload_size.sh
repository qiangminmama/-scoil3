F=/opt/wm/weights/seva/modelv1.1.safetensors.partial
a=$(stat -c %s $F 2>/dev/null || echo 0); sleep 8; b=$(stat -c %s $F 2>/dev/null || echo 0)
echo "remote partial: $a -> $b bytes ($(( (b-a)/8/1024 )) KB/s) at $(date +%T)"
ls -la /opt/wm/weights/seva/
