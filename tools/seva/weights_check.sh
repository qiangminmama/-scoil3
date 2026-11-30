ls -la /opt/wm/weights/ 2>&1
find / -xdev -maxdepth 6 -type d \( -iname '*sdxl*' -o -iname '*stable-virtual*' -o -iname '*seva*' \) 2>/dev/null | head
ls ~/.cache/huggingface/hub 2>&1 | head
timeout 15 curl -s -o /dev/null -w 'seva config via mirror: %{http_code}\n' https://hf-mirror.com/stabilityai/stable-virtual-camera/resolve/main/model.safetensors
timeout 15 curl -s https://hf-mirror.com/api/models/stabilityai/stable-virtual-camera | head -c 1500; echo
