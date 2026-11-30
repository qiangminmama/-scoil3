cd /tmp
for m in fire colorama open_clip timm ftfy kornia scipy cv2 tqdm PIL imageio roma einops numpy diffusers; do
  /opt/wm/venv/bin/python -c "import $m; print('$m', getattr($m, '__version__', 'ok'))" 2>&1 | tail -1
done
echo '== pip config'; /opt/wm/venv/bin/pip config list 2>/dev/null; cat /etc/pip.conf 2>/dev/null
echo '== weights'; ls -la /opt/wm/weights/seva /opt/wm/weights/seva/* 2>/dev/null
df -h / | tail -1
