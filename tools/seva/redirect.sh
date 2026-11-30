kill 1257046 2>/dev/null && echo "killed stale direct-github curl"
umask 077; printf 'Authorization: Bearer %s\n' "$(cat /root/.cache/huggingface/token)" > /root/.cache/huggingface/auth_header
U=https://hf-mirror.com/stabilityai/stable-virtual-camera/resolve/main/modelv1.1.safetensors
echo "== redirect target"
timeout 20 curl -sS -o /dev/null -D - -H @/root/.cache/huggingface/auth_header "$U" | grep -iE '^(HTTP|location)' | sed -E 's/(Signature|X-Amz-Signature|Key-Pair-Id|Policy)=[^&]*/\1=***/g' | cut -c1-200
echo "== 20s speed test via redirect"
timeout 25 curl -sSL -o /tmp/seva_speed.bin -r 0-200000000 --max-time 20 -w 'got %{size_download} B, %{speed_download} B/s, http %{http_code}\n' -H @/root/.cache/huggingface/auth_header "$U" 2>&1
rm -f /tmp/seva_speed.bin
